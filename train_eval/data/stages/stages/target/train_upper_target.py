from typing import Dict
import logging

from configs.base.configs import Configs
from data.data_tag import DataTag
from data.dataset.data import Data
from data.model_tag import ModelTag
from data.stages.epoch_stages.init_stage import EpochInitStage
from data.stages.stage_types import Stages
from data.stages.stages.target.abstract_train_target import AbstractTrainTargetStage
from data.types.data_type import DataType
from data.types.domain_type import DomainType
from data.types.model_type import ModelType
from model.managers.dropout_manager import DropoutManager
from model.managers.mixup_manager import MixupManager
from model.managers.pseudo_label_manager import PseudoLabelManager
from model.model import Model


class TrainUpperTargetStage(AbstractTrainTargetStage):
    def __init__(self) -> None:
        super().__init__(Stages.TRAIN_UPPER_TARGET, True, None, target_data_type=DataType.TRAIN)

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

    def _init_epoch(self, init_stage: EpochInitStage) -> None:
        pass

    def get_action_completed(self) -> bool:
        return super().get_action_completed()

    def get_train_status(self) -> Dict[str, float | int]:
        return {}
