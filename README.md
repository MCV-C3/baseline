# C3 project: image classification

Team repository for the C3 project (Machine Learning for Computer Vision, MCV).
The project is image classification on the
[Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), first with
handcrafted features (Bag of Visual Words) and then with learned ones.
The initial challenge uses **only the cat images and classes** (12 cat breeds);
follow the weekly slides for any change.

## Dataset

From the repository root:

```bash
wget https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz
wget https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz
tar -xzf images.tar.gz && tar -xzf annotations.tar.gz
python prepare_data.py
```

This creates `data/pets_cats/train/<Breed>/` and `data/pets_cats/test/<Breed>/`
(12 cat breeds, official split). `data/` and the archives are git-ignored: don't commit them.
Every week's `main.py` reads from `data/pets_cats` (set the `C3_DATA` environment
variable to use another location).

## Weekly parts

Keep each week's work in its own folder: `Week1`, `Week2`, `Week3`, `Week4`.
Each week, deliver a single Python notebook with all experiments, code, plots and
explanations, **everything executed**.

To submit a week, push your work and then a tag with the week's name:

```bash
git tag week1
git push origin week1
```

(`week2`, `week3`, `week4` for the following weeks.) The slide presentation is
delivered on the Virtual Campus.
