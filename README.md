# Final Project Data 471
# Task 13, bts
Reproduces results:
'cd bts'

To train a fresh submission model:
create a venv using requirements.txt, and then run the jupyter notebook.

To evaluate:
'python bts.py --split {your split name here}

# Task 14, arXiv

Reproduce results:
`cd arXiv` 

To train a fresh submission model:
`python train.py --data-dir /path/to/data --out /path/to/model.joblib`

To evaluate:
`python main.py --split dev --model model.joblib`
