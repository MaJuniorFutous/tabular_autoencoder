import math

def declare_emb_dims(
    data, 
    cat_features: list = None,
    cat_knowns: list = None,
    exponent: float = 0.65,
    max_emb_size: int = 100,
    embedding_map: dict = None):
    '''
    embedding_map = {
        "user": (4576, 100),
        "time_of_day": (4, 3),
        ...
    }
    '''
    if embedding_map is not None:
        emb_dims = [embedding_map[i] for i in cat_features]
    else:
        #* https://leeroopedia.com/index.php/Heuristic%3AFastai_Fastbook_Embedding_Size_Rule?utm_source=chatgpt.com
        emb_dims = [(int(data[i].nunique() if i in cat_knowns else data[i].nunique() + 1), min(max_emb_size, max(3, math.floor(data[i].nunique() ** exponent)))) for i in cat_features]

    return emb_dims