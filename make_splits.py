"""Create fixed SUIM train/validation filename manifests for all authors."""

import argparse
import json
from pathlib import Path
import random

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--images',default='data/SUIM/train_val/images')
    p.add_argument('--out',default='splits')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--val-fraction',type=float,default=0.1)
    args=p.parse_args()
    if not (0 < args.val_fraction < 0.5):
        raise ValueError('val fraction should be in (0, 0.5)')
    image_directory = Path(args.images)
    if not image_directory.is_dir():
        raise FileNotFoundError(f'SUIM image directory does not exist: {image_directory}')
    names = sorted(
        path.name
        for path in image_directory.iterdir()
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'}
    )
    if not names:
        raise FileNotFoundError(f'no images found at {image_directory}')
    random.Random(args.seed).shuffle(names)
    nval = max(1, int(len(names) * args.val_fraction))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'train.txt').write_text('\n'.join(names[nval:])+'\n',encoding='utf-8')
    (out/'val.txt').write_text('\n'.join(names[:nval])+'\n',encoding='utf-8')
    (out/'split_config.json').write_text(
        json.dumps(
            {
                'dataset': 'SUIM train_val images',
                'image_directory': str(image_directory.resolve()),
                'seed': args.seed,
                'validation_fraction_requested': args.val_fraction,
                'total_images': len(names),
                'train_images': len(names) - nval,
                'validation_images': nval,
                'official_test_images_included': False,
            },
            indent=2,
        ) + '\n',
        encoding='utf-8',
    )
    print(f'Train {len(names)-nval}, Val {nval} : {out}')


if __name__=='__main__':
    main()
