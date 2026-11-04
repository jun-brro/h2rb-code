"""RLDX-1-IMG fine-tuning on canonical LeRobot data with A/B ablations."""
import argparse
import json
import os
from pathlib import Path
from dataclasses import fields
import numpy as np
import torch
from transformers import TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint
from huggingface_hub import snapshot_download
from rldx.configs.base_config import Config
from rldx.configs.model.rldx import RLDXConfig
from rldx.data.types import ModalityConfig, ActionConfig, ActionRepresentation, ActionType, ActionFormat
from rldx.data.embodiment_tags import EmbodimentTag
from rldx.model.core.processing_rldx import RLDXProcessor
from rldx.model.core.setup import RLDXPipeline
from rldx.data.dataset.standard_mixture_dataset import StandardMixtureDataset
from rldx.experiment.trainer import RLDXTrainer
from rldx.experiment.utils import CheckpointFormatCallback
from h2rb.policy.action_model import install
from h2rb.data.policy_dataset import PolicyDataset
from h2rb.data.latent_cache import LatentCache


def resolve_checkpoint(value):
    path = Path(value)
    if path.is_dir():
        return path.resolve()
    return Path(snapshot_download(value))


def make_modalities(spec, horizon):
    state_keys = spec.get('state_keys', ['vector'])
    action_keys = spec.get('action_keys', ['vector'])
    return dict(video=ModalityConfig(delta_indices=[0], modality_keys=spec.get('video_keys', ['rgb'])),
                state=ModalityConfig(delta_indices=[0], modality_keys=state_keys),
                action=ModalityConfig(delta_indices=list(range(horizon)), modality_keys=action_keys,
                    action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF, format=ActionFormat.DEFAULT) for _ in action_keys]),
                language=ModalityConfig(delta_indices=[0], modality_keys=['annotation.human.task_description']))


class CanonicalPipeline(RLDXPipeline):
    def __init__(self, config, output, recipe):
        self.recipe = recipe
        super().__init__(config, output)

    def _create_dataset(self, save_cfg_dir):
        cfg = self.config.model
        self.processor = RLDXProcessor(modality_configs=self.config.data.modality_configs,
            statistics=None, embodiment_id_mapping=self.recipe.get('embodiment_id_mapping'),
            model_name=cfg.model_name, model_type=cfg.backbone_model_type,
            image_max_area=cfg.image_max_area, image_resize_m=cfg.image_resize_m,
            color_jitter_params=cfg.color_jitter_params, max_state_dim=cfg.max_state_dim,
            max_action_dim=cfg.max_action_dim, max_action_horizon=cfg.action_horizon,
            use_relative_action=cfg.use_relative_action, use_percentiles=cfg.use_percentiles,
            transformers_loading_kwargs=self.transformers_loading_kwargs)
        datasets, weights = [], []
        for spec in self.recipe['datasets']:
            tag = spec.get('embodiment_tag', 'general_embodiment')
            cache = None
            if cfg.h2rb_actlat_mode:
                cache = LatentCache(spec['latent_cache'], self.recipe['tokenizer_weights'],
                                    self.recipe['tokenizer_stats'], cfg.action_horizon, cfg.max_action_dim)
            geometry = spec.get('geometry_root') if cfg.h2rb_geometry_weight else None
            if cfg.h2rb_geometry_weight and geometry is None:
                raise ValueError('Every aligned source needs an explicit geometry sidecar directory.')
            datasets.append(PolicyDataset(dataset_path=spec['path'],
                modality_configs=self.config.data.modality_configs[tag], embodiment_tag=EmbodimentTag(tag),
                video_backend=self.recipe.get('video_backend', 'torchcodec'), allow_padding=False,
                domain=spec['domain'], latent_cache=cache, geometry_root=geometry))
            weights.append(float(spec['weight']))
        train = StandardMixtureDataset(datasets, weights, self.processor, seed=self.config.data.seed,
            sampling_mode=self.recipe.get('sampling_mode', 'deterministic_full_cycle_matched'))
        return train, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--alignment', choices=['on', 'off'], default='on')
    parser.add_argument('--latent-actions', choices=['on', 'off'], default='on')
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--batch-size', type=int, default=64, help='Global batch size.')
    parser.add_argument('--save-steps', type=int, default=1000)
    args = parser.parse_args()
    recipe = json.loads(Path(args.recipe).read_text())
    output = Path(args.output)
    seed = int(recipe.get('seed', 42))
    resolved = dict(recipe, alignment=args.alignment, latent_actions=args.latent_actions,
                    steps=args.steps, batch_size=args.batch_size, seed=seed)
    contract_path = output / 'resolved_recipe.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != resolved:
        raise ValueError('Resume recipe changed; choose a fresh output directory.')
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    install()
    checkpoint = resolve_checkpoint(recipe.get('base_model', 'RLWRLD/RLDX-1-PT-IMG'))
    base = json.loads((checkpoint / 'config.json').read_text())
    base.update(recipe.get('model_overrides', {}))
    base.update(h2rb_geometry_weight=.2 if args.alignment == 'on' else 0.,
                h2rb_actlat_mode=args.latent_actions == 'on', h2rb_adapter_width=256,
                cog_adapter_activation='silu', video_length=1, state_dropout_prob=0.,
                freeze_cog_tokens=True, tune_llm=False, tune_visual=False, tune_top_llm_layers=0,
                general_embodiment_train_ratio=0)
    if not base.get('color_jitter_params'):
        base['color_jitter_params'] = dict(brightness=.3, contrast=.4, saturation=.5, hue=.08)
    cfg = Config()
    cfg.model = RLDXConfig(**base)
    if cfg.model.h2rb_actlat_mode and cfg.model.max_action_dim != 64:
        raise ValueError('This recipe requires a 64-dimensional latent action expert.')
    cfg.data.seed = seed
    cfg.data.modality_configs = {spec.get('embodiment_tag', 'general_embodiment'):
                                 make_modalities(spec, cfg.model.action_horizon) for spec in recipe['datasets']}
    cfg.training.start_from_checkpoint = str(checkpoint)
    cfg.training.output_dir = str(output)
    save_cfg = output / 'experiment_cfg'
    save_cfg.mkdir(exist_ok=True)
    pipeline = CanonicalPipeline(cfg, save_cfg, recipe)
    pipeline.setup()
    pipeline.processor.save_pretrained(output / 'processor')
    cfg.model.save_pretrained(output)
    if int(os.environ.get('RANK', '0')) == 0:
        contract_path.write_text(json.dumps(resolved, indent=2))
    devices = int(os.environ.get('WORLD_SIZE', '1'))
    if args.batch_size % devices:
        raise ValueError('Global batch size must be divisible by the distributed world size.')
    training = TrainingArguments(output_dir=str(output), max_steps=args.steps,
        per_device_train_batch_size=args.batch_size // devices, gradient_accumulation_steps=1,
        learning_rate=1e-4, lr_scheduler_type='cosine', warmup_ratio=.05, weight_decay=1e-5,
        optim='adamw_torch_fused',
        save_steps=args.save_steps, save_total_limit=2, logging_steps=10, bf16=True,
        remove_unused_columns=False, dataloader_num_workers=int(recipe.get('workers', 4)),
        deepspeed=str(Path(__file__).resolve().parent.parent / 'rldx/configs/deepspeed/zero2_config.json') if devices > 1 else None,
        report_to='none', seed=seed, ddp_find_unused_parameters=False)
    trainer = RLDXTrainer(model=pipeline.model, args=training, train_dataset=pipeline.train_dataset,
        data_collator=pipeline.data_collator, callbacks=[CheckpointFormatCallback(
            run_name=output.name, exp_cfg_dir=save_cfg, processor_dir=output / 'processor')])
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(output)))
    if trainer.is_world_process_zero() and trainer.state.global_step >= args.steps:
        trainer.save_model(str(output / 'final'))
        pipeline.processor.save_pretrained(output / 'final/processor')


if __name__ == '__main__':
    main()
