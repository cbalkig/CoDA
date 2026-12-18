import logging
from typing import Optional, Type, Dict, Tuple

import torch
import torch.nn.utils as nn_utils

from configs.base.configs import Configs
from data.data_tag import DataTag
from data.loss.loss import Loss
from data.loss.mixup_loss import MixupCriterion
from data.model_tag import ModelTag
from data.stages.epoch_stages.train_stage import EpochTrainStage
from data.stages.stage_base import StageBase
from data.stages.stage_types import Stages
from data.stages.stages.abstract_train import AbstractTrainStage
from data.types.data_type import DataType
from data.types.domain_type import DomainType
from data.types.model_type import ModelType
from util.device_detector import DeviceDetector


class AbstractTrainTargetStage(AbstractTrainStage):
    def __init__(self, stage: Stages, continuous: bool, next_stage: Optional[Type[StageBase]], target_data_type: DataType = DataType.PSEUDO_LABEL) -> None:
        super().__init__(DomainType.TARGET, stage, continuous, next_stage)
        self.target_data_type = target_data_type

    def get_improvement(self, losses: Dict[ModelTag, Loss], f1s: Dict[ModelTag, float]) -> Tuple[
        Dict[ModelTag, float], Dict[ModelTag, float]]:
        loss, f1 = self._get_improvement(
            [ModelTag(DataTag(DomainType.TARGET, DataType.VALIDATION), DomainType.TARGET)],
            losses, f1s)

        return loss, f1

    def run(self, train_stage: EpochTrainStage) -> None:
        train_stage.model.get_models(self.domain).train()

        source_data = train_stage.data.get_train_dataloaders(DataTag(DomainType.SOURCE, DataType.TRAIN))
        target_data = train_stage.data.get_train_dataloaders(DataTag(self.domain, self.target_data_type))

        fe = train_stage.model.get_model(self.domain, ModelType.FEATURE_EXTRACTOR)
        mlp = train_stage.model.get_model(self.domain, ModelType.CLASSIFIER)

        if source_data is not None and target_data is not None:
            self.trained = True
            source_loader, source_class_weights, source_samples_per_classes = source_data
            logging.info(f"Source Data loaded: {len(source_loader.dataset)} samples")
            logging.info(f'Source Samples per class: {source_samples_per_classes}')
            logging.info(f'Source Class weights: {source_class_weights}')

            target_loader, target_class_weights, target_samples_per_classes = target_data
            logging.info(f"Target Data loaded: {len(target_loader.dataset)} samples")
            logging.info(f'Target Samples per class: {target_samples_per_classes}')
            logging.info(f'Target Class weights: {target_class_weights}')

            source_criterion = MixupCriterion(train_stage.data.number_of_classes, source_class_weights,
                                              source_samples_per_classes,
                                              train_stage.mixup_manager.mixup_prob,
                                              mode=Configs().mixup_criterion.mode(self.stage),
                                              cutmix_alpha=Configs().mixup_criterion.cutmix_alpha(self.stage),
                                              mixup_alpha=Configs().mixup_criterion.mixup_alpha(self.stage),
                                              label_smoothing=Configs().mixup_criterion.label_smoothing(self.stage),
                                              switch_prob=Configs().mixup_criterion.switch_prob(self.stage))

            target_criterion = MixupCriterion(train_stage.data.number_of_classes, target_class_weights,
                                              target_samples_per_classes,
                                              train_stage.mixup_manager.mixup_prob,
                                              mode=Configs().mixup_criterion.mode(self.stage),
                                              cutmix_alpha=Configs().mixup_criterion.cutmix_alpha(self.stage),
                                              mixup_alpha=Configs().mixup_criterion.mixup_alpha(self.stage),
                                              label_smoothing=Configs().mixup_criterion.label_smoothing(self.stage),
                                              switch_prob=Configs().mixup_criterion.switch_prob(self.stage))

            optimizer_fe = train_stage.model.get_optimizer(self.domain, ModelType.FEATURE_EXTRACTOR)
            optimizer_mlp = train_stage.model.get_optimizer(self.domain, ModelType.CLASSIFIER)

            target_iter = iter(target_loader)
            for i, source_batch in enumerate(source_loader):
                _, source_images, source_labels, _ = source_batch

                try:
                    target_batch = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_loader)
                    target_batch = next(target_iter)

                _, target_images, target_labels, _ = target_batch
                if len(source_images) < 2 or len(target_images) < 2:
                    continue

                source_images = DeviceDetector().to(source_images)
                source_labels = DeviceDetector().to(source_labels)

                target_images = DeviceDetector().to(target_images)
                target_labels = DeviceDetector().to(target_labels)

                source_images, source_labels = source_criterion.prepare_batch(source_images, source_labels)
                target_images, target_labels = target_criterion.prepare_batch(target_images, target_labels)

                optimizer_fe.zero_grad(set_to_none=True)
                optimizer_mlp.zero_grad(set_to_none=True)

                logits = mlp(fe(source_images))
                source_loss_value = source_criterion(logits, source_labels)

                logits = mlp(fe(target_images))
                target_loss_value = target_criterion(logits, target_labels)

                final_loss = (
                                     source_loss_value * train_stage.lambdas.in_domain.classification) * train_stage.lambdas.source + (
                                     target_loss_value * train_stage.lambdas.in_domain.classification) * train_stage.lambdas.target

                final_loss.backward()

                nn_utils.clip_grad_norm_(fe.parameters(), self._CLIP_MAX_NORM)
                nn_utils.clip_grad_norm_(mlp.parameters(), self._CLIP_MAX_NORM)

                optimizer_fe.step()
                optimizer_mlp.step()

                logging.debug(f"Final Loss: {final_loss.item():.10f}")

                train_stage.total_loss.losses[self.domain].classification.add(
                    Loss(value=final_loss, item_count=source_images.size(0) + target_images.size(0)))
        else:
            self.trained = False
            train_stage.total_loss.losses[self.domain].classification.add(
                Loss(value=torch.tensor(0), item_count=0))

        DeviceDetector().empty_cache()

        train_stage.train_epoch_status.source_num_unfrozen_layers = fe.number_of_unfrozen_layers
        train_stage.train_epoch_status.source_num_layers = fe.number_of_layers
