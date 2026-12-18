import logging
from collections import defaultdict
from typing import Dict, List, Tuple

import torch

from configs.base.configs import Configs
from data.data_tag import DataTag
from data.dataset.data import Data
from data.dataset.file import FileDataset
from data.file.path import StoragePath
from data.model_tag import ModelTag
from data.stages.epoch_stages.init_stage import EpochInitStage
from data.stages.stage_status import StageStatus
from data.stages.stage_types import Stages
from data.stages.stages.target.abstract_train_target import AbstractTrainTargetStage
from data.types.data_type import DataType
from data.types.domain_type import DomainType
from data.types.model_type import ModelType
from data.types.operation_type import OperationType
from model.managers.dropout_manager import DropoutManager
from model.managers.mixup_manager import MixupManager
from model.managers.pseudo_label_manager import PseudoLabelManager
from model.model import Model
from util.device_detector import DeviceDetector


class TrainTargetStage(AbstractTrainTargetStage):
    def __init__(self) -> None:
        super().__init__(Stages.TRAIN_TARGET, True, None)

        self.pseudo_label_completed = None
        self.pseudo_label_thresholds: Dict[str, float] = {}

    def _preprocess(self, epoch: int, model: Model, data: Data, dropout_manager: DropoutManager,
                    mixup_manager: MixupManager, pseudo_label_manager: PseudoLabelManager) -> None:
        data.sample_training([DataTag(DomainType.SOURCE, DataType.TRAIN), DataTag(DomainType.TARGET, DataType.TRAIN)])
        data.sample_evaluation([DomainType.TARGET])

        if not self.resume:
            tag = ModelTag(DataTag(DomainType.SOURCE, DataType.VALIDATION), eval_on=DomainType.SOURCE).best_model_tag
            model.load(model.model_folder_path.join(tag), weights_only=True)
            model.copy_model(DomainType.SOURCE, DomainType.TARGET)
            model.remove_models(DomainType.SOURCE)

            model.get_model(DomainType.TARGET, ModelType.FEATURE_EXTRACTOR).set_dropout(
                Configs().feature_extractor.drop_rate(self.stage),
                Configs().feature_extractor.drop_path_rate(self.stage))

            model.get_model(DomainType.TARGET, ModelType.CLASSIFIER).set_dropout(
                Configs().classifier.drop_rate(self.stage))

            if not Configs().feature_extractor.unfrozen_all_layers:
                model.get_model(DomainType.TARGET, ModelType.FEATURE_EXTRACTOR).freeze_all()

            logging.warning(f'Model initialized from {tag}')

            pseudo_label_manager.add(epoch,
                                     initial_threshold=Configs().pseudo_label.initial_threshold(self.stage),
                                     final_threshold=Configs().pseudo_label.final_threshold(self.stage),
                                     delta=Configs().pseudo_label.delta(self.stage),
                                     op_type=Configs().pseudo_label.type(self.stage))

    def _pseudo_label(self, init_stage: EpochInitStage) -> Tuple[
        Dict[int, List[StoragePath]], Dict[str, List[StoragePath]], Dict[str, List[StoragePath]], Dict[
            str, List[StoragePath]]]:
        label_encoder = init_stage.data.label_encoder
        init_stage.model.get_models(self.domain).eval()
        init_stage.data.sample_evaluation([DomainType.TARGET])

        loader, class_weights, samples_per_classes = init_stage.data.get_evaluation_dataloaders(
            DataTag(self.domain, DataType.TRAIN))

        fe = init_stage.model.get_model(self.domain, ModelType.FEATURE_EXTRACTOR)
        mlp = init_stage.model.get_model(self.domain, ModelType.CLASSIFIER)
        class_names = label_encoder.classes_.tolist()

        confs_map: Dict[str, List[torch.Tensor]] = {}

        all_confs: List[torch.Tensor] = []
        all_preds: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []
        all_paths: List[str] = []

        for batch in loader:
            _, images, labels, paths = batch

            images = DeviceDetector().to(images)
            with torch.no_grad():
                features = fe(images)
                logits = mlp(features)
                probs = torch.softmax(logits, dim=1)
                confs, preds = torch.max(probs, dim=1)

            all_confs += confs.cpu().tolist()
            all_preds += preds.cpu().tolist()
            all_labels += labels.tolist()
            all_paths += list(paths)

            for conf, lbl in zip(confs, preds):
                label_name = class_names[int(lbl)]

                if label_name not in confs_map:
                    confs_map[label_name] = []

                confs_map[label_name].append(conf.cpu())

        DeviceDetector().empty_cache()

        if init_stage.pseudo_label_manager.type == 'dynamic_top':
            percentage_threshold = init_stage.pseudo_label_manager.get()
            sorted_thresholds: Dict[str, float] = {}

            for c in label_encoder.classes_.tolist():
                conf_list = confs_map.get(c, [])
                if not conf_list:
                    sorted_thresholds[c] = 1.1  # > 1.0 ⇒ nothing passes for that class
                    continue

                conf_list = confs_map[c]
                conf_tensor = torch.stack(conf_list)
                sorted_confs, _ = torch.sort(conf_tensor, descending=True)
                n = len(sorted_confs)
                k = max(1, int(n * percentage_threshold))

                top_k = sorted_confs[:k]
                threshold = top_k[-1].item()

                sorted_thresholds[c] = threshold

            self.pseudo_label_thresholds = sorted_thresholds

        pseudo_labels: Dict[int, List[StoragePath]] = defaultdict(list)
        pseudo_labeled_samples: Dict[str, List[StoragePath]] = defaultdict(list)
        correct_pseudo_labeled_samples: Dict[str, List[StoragePath]] = defaultdict(list)
        incorrect_pseudo_labeled_samples: Dict[str, List[StoragePath]] = defaultdict(list)

        thresholds = []
        for pred in all_preds:
            label_name = class_names[int(pred)]
            thr = self.pseudo_label_thresholds[label_name]
            thresholds.append(thr)

        mask = torch.tensor(all_confs) >= torch.tensor(thresholds)
        chosen_idx = torch.nonzero(mask, as_tuple=True)[0]

        for i in chosen_idx.tolist():
            pred_lbl = int(all_preds[i])
            true_lbl = int(all_labels[i])
            p = StoragePath(all_paths[i])

            pseudo_labeled_samples[class_names[pred_lbl]].append(p)
            pseudo_labels[pred_lbl].append(p)

            if pred_lbl != true_lbl:
                incorrect_pseudo_labeled_samples[f'{class_names[true_lbl]}_as_{class_names[pred_lbl]}'].append(
                    p)
            else:
                correct_pseudo_labeled_samples[f'{class_names[true_lbl]}'].append(
                    p)

        DeviceDetector().empty_cache()
        return pseudo_labels, pseudo_labeled_samples, correct_pseudo_labeled_samples, incorrect_pseudo_labeled_samples

    def _init_epoch(self, init_stage: EpochInitStage) -> None:
        if init_stage.stage_scheduler.stage_status in [StageStatus.PLATEAU, StageStatus.FLUCTUATING]:
            init_stage.pseudo_label_manager.step(init_stage.epoch)

        if init_stage.pseudo_label_manager.type == 'fixed':
            for c in init_stage.data.label_encoder.classes_:
                self.pseudo_label_thresholds[c] = init_stage.pseudo_label_manager.get()

        self.pseudo_label_completed = init_stage.pseudo_label_manager.completed()

        pseudo_labels, pseudo_labeled_samples, correct_pseudo_labeled_samples, incorrect_pseudo_labeled_samples = self._pseudo_label(
            init_stage)

        init_stage.data.data_sets[OperationType.TRAINING][
            DataTag(DomainType.TARGET, DataType.PSEUDO_LABEL)] = FileDataset(
            data_augment=True, label_encoder=init_stage.data.label_encoder,
            num_classes=len(init_stage.data.label_encoder.classes_),
            paths=pseudo_labels)

        init_stage.data.data_sets[OperationType.EVALUATION][
            DataTag(DomainType.TARGET, DataType.PSEUDO_LABEL)] = FileDataset(
            data_augment=False, label_encoder=init_stage.data.label_encoder,
            num_classes=len(init_stage.data.label_encoder.classes_),
            paths=pseudo_labels)

        init_stage.data.set_data_loaders()

        self.pseudo_labeled_samples = pseudo_labeled_samples
        self.correct_pseudo_labeled_samples = correct_pseudo_labeled_samples
        self.incorrect_pseudo_labeled_samples = incorrect_pseudo_labeled_samples

        logging.debug(
            f'Epoch: {init_stage.epoch} - Thresholds: {self.pseudo_label_thresholds} - Pseudo Label Items Length: {len(init_stage.data.data_sets[OperationType.TRAINING][DataTag(DomainType.TARGET, DataType.PSEUDO_LABEL)])}')

    def get_action_completed(self) -> bool:
        return super().get_action_completed() and self.pseudo_label_completed

    def get_train_status(self) -> Dict[str, float | int]:
        pseudo_labeled_samples: Dict[str, int] = defaultdict(int)
        correct_pseudo_labeled_samples: Dict[str, int] = defaultdict(int)
        incorrect_pseudo_labeled_samples: Dict[str, int] = defaultdict(int)

        for key in self.pseudo_labeled_samples.keys():
            pseudo_labeled_samples[key] = len(self.pseudo_labeled_samples[key])

        correct_pseudo_labels = 0
        incorrect_pseudo_labels = 0

        for key in self.correct_pseudo_labeled_samples.keys():
            correct_pseudo_labeled_samples[key] = len(self.correct_pseudo_labeled_samples[key])
            correct_pseudo_labels += correct_pseudo_labeled_samples[key]

        for key in self.incorrect_pseudo_labeled_samples.keys():
            incorrect_pseudo_labeled_samples[key] = len(self.incorrect_pseudo_labeled_samples[key])
            incorrect_pseudo_labels += incorrect_pseudo_labeled_samples[key]

        return {
            "pseudo_label_counts": pseudo_labeled_samples,
            "correct_pseudo_label_counts": correct_pseudo_labeled_samples,
            "incorrect_pseudo_label_counts": incorrect_pseudo_labeled_samples,
            "pseudo_label_thresholds": self.pseudo_label_thresholds,
            "correct_pseudo_labels": correct_pseudo_labels,
            "incorrect_pseudo_labels": incorrect_pseudo_labels,
        }
