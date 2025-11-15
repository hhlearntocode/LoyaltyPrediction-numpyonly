import numpy as np

def load_data(filepath):
    data = []
    with open(filepath, 'r') as f:
        lines = f.readlines()
        header = lines[0].strip().replace('"', '').split(',')
        for line in lines[1:]:
            data.append(line.strip().replace('"', '').split(','))
    return np.array(data), header

def get_column_index(header, col_name):
    return header.index(col_name)

def encode_categorical(data, unique_values=None):
    if unique_values is None:
        unique_values = np.unique(data)
    encoding_map = {val: idx for idx, val in enumerate(unique_values)}
    encoded = np.array([encoding_map.get(val, -1) for val in data])
    return encoded, unique_values

def standardize(data):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std[std == 0] = 1
    return (data - mean) / std, mean, std

def train_test_split(X, y, test_size=0.2, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    test_size_n = int(n_samples * test_size)
    test_indices = indices[:test_size_n]
    train_indices = indices[test_size_n:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]
