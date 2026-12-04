# Final Project Data 471
# Task 14, arXiv

Reproduce results:
`cd arXiv` 

To train a fresh submission model:
`python train.py --data-dir /path/to/data --out /path/to/model.joblib`

To evaluate:
`python main.py --split dev --model model.joblib`

