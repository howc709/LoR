import ast

import numpy as np
from tqdm import tqdm


class Data_Loader:
    def __init__(self, options):
        data_file = options['dir_name']
        index_file = options['dir_name_index']

        print('Read datasets')
        rows = list(open(data_file, 'r').readlines())
        sequences = [row[:-1].split(',') for row in tqdm(rows)]

        print('Obtain the unique items')
        unique_items = set()
        for seq in tqdm(sequences):
            unique_items.update(seq)

        print('Generate the item index dictionary')
        self.item_dict = {'0': 0}
        for idx, key in enumerate(tqdm(sorted(unique_items, key=int))):
            self.item_dict[key] = idx

        print('Map the raw data to item indices')
        self.item = np.array([[self.item_dict[x] for x in seq] for seq in tqdm(sequences)])
        self.embed_len = len(self.item_dict)

        with open(index_file, 'w') as f:
            f.write(str(self.item_dict))
        print('The index has been written to {}'.format(index_file))


class Data_Loader_Sup:
    def __init__(self, options):
        data_file = options['dir_name']
        index_file = options['dir_name_index']
        self.item_dict = self.read_dict(index_file)

        print('Read datasets')
        rows = list(open(data_file, 'r').readlines())
        sep = ',,'
        source = [row[:-1].split(sep)[0] for row in tqdm(rows)]
        target = [row[:-1].split(sep)[1] for row in tqdm(rows)]

        print('Map the source sequences to item indices')
        self.item = self.map_dict(self.item_dict, source)
        self.item_seq_len = self.item.shape[1]

        print('Obtain the unique targets')
        unique_targets = set()
        for labels in tqdm(target):
            unique_targets.update(labels.split(','))

        print('Generate the target index dictionary')
        self.target_dict = {}
        for idx, key in enumerate(tqdm(sorted(unique_targets, key=int))):
            self.target_dict[key] = idx
        self.target_len = len(self.target_dict)

        print('Map targets to indices')
        examples = []
        for source_line, labels in zip(self.item, target):
            for label in labels.split(','):
                examples.append(np.append(source_line, np.array(self.target_dict[label], dtype=np.int64)))
        self.example = np.array(examples)
        print('Number of targets: {}'.format(self.target_len))

    @staticmethod
    def read_dict(path):
        with open(path, 'r') as f:
            return ast.literal_eval(f.read())

    @staticmethod
    def map_dict(index_dict, values):
        mapped = []
        for value in tqdm(values):
            mapped.append([index_dict[x] for x in value.split(',')])
        return np.array(mapped)

