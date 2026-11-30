"""Build the C3 dataset (Oxford-IIIT Pet, cats only) in an ImageFolder layout.

Download and extract the two archives first (from the repository root):

    wget https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz
    wget https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz
    tar -xzf images.tar.gz && tar -xzf annotations.tar.gz

Then run:

    python prepare_data.py

Result (one folder per cat breed, official trainval/test split):

    data/pets_cats/train/<Breed>/<image>.jpg
    data/pets_cats/test/<Breed>/<image>.jpg
"""
import argparse
import os
import shutil


def build(images_dir: str, annotations_dir: str, out_dir: str) -> None:
    splits = {"train": "trainval.txt", "test": "test.txt"}
    for split, list_file in splits.items():
        count = 0
        with open(os.path.join(annotations_dir, list_file)) as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                name, _class_id, species, _breed_id = line.split()
                if species != "1":  # 1 = cat, 2 = dog
                    continue
                breed = name.rsplit("_", 1)[0]
                src = os.path.join(images_dir, name + ".jpg")
                if not os.path.exists(src):
                    continue
                dst_dir = os.path.join(out_dir, split, breed)
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(src, os.path.join(dst_dir, name + ".jpg"))
                count += 1
        print(f"{split}: {count} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default="images")
    parser.add_argument("--annotations", default="annotations")
    parser.add_argument("--out", default=os.path.join("data", "pets_cats"))
    args = parser.parse_args()
    build(args.images, args.annotations, args.out)
