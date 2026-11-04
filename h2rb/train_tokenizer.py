"""Train the paper's action-only VAE; checkpoints include optimizer resume state."""
import argparse
import json
from pathlib import Path
import os
from h2rb.tokenizer.loader import sha256_file
from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from h2rb.data.actions import ActionWindows
from h2rb.tokenizer.model import ActionTokenizer


class ExportTokenizer(TrainerCallback):
    def __init__(self, stats):
        self.stats = stats

    def on_save(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            model.save_pretrained(Path(args.output_dir) / f'checkpoint-{state.global_step}' / 'tokenizer', self.stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'stats', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--batch-size', type=int, default=256, help='Per-device batch size.')
    p.add_argument('--save-steps', type=int, default=5000)
    p.add_argument('--reg-weight', type=float, default=.03)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    contract = dict(manifest_sha256=sha256_file(args.manifest), stats_sha256=sha256_file(args.stats),
                    steps=args.steps, batch_size=args.batch_size, reg_weight=args.reg_weight, seed=args.seed,
                    regularizer_gather='autograd_sum')
    path = output / 'training_contract.json'
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError('Resume data/recipe changed; choose a fresh output directory.')
    if int(os.environ.get('RANK', '0')) == 0:
        path.write_text(json.dumps(contract, indent=2))
    set_seed(args.seed)
    stats = json.loads(Path(args.stats).read_text())
    data = ActionWindows(args.manifest, args.stats)
    val = ActionWindows(args.manifest, args.stats, split='val')
    model = ActionTokenizer(action_dim=len(stats['min']), reg_weight=args.reg_weight)
    training = TrainingArguments(output_dir=args.output, max_steps=args.steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=5e-5, warmup_ratio=.05, lr_scheduler_type='constant', weight_decay=1e-5,
        save_steps=args.save_steps, save_total_limit=2, eval_strategy='steps', eval_steps=1000,
        logging_steps=10, bf16=True, dataloader_num_workers=args.workers,
        dataloader_drop_last=True, remove_unused_columns=False, report_to='none', seed=args.seed,
        ddp_find_unused_parameters=False)
    trainer = Trainer(model=model, args=training, train_dataset=data, eval_dataset=val,
                      callbacks=[ExportTokenizer(stats)])
    ck = get_last_checkpoint(args.output) if Path(args.output).exists() else None
    trainer.train(resume_from_checkpoint=ck)
    if trainer.is_world_process_zero():
        model.save_pretrained(Path(args.output) / 'tokenizer', stats)


if __name__ == '__main__':
    main()
