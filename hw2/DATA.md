# Данные Дзена

Пак Артур Валентинович

1. Распакуйте [архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0). Положите `user_ratings.gz` и `item_meta.gz` в `hw2/data/` или укажите папку через `ZEN_DATA_DIR`.
2. Из каталога `hw2` установите зависимости (`python -m pip install -r requirements.txt`) и выполните ячейки `experiments.ipynb`. Рекомендуется Python 3.11 или 3.12.

Запуск из терминала:

```sh
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 experiments.ipynb
```
