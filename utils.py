"""Shared helpers for the FRAME pipeline."""

import os


def remap_dataset_path(stored_path, path_map):
    """Rewrite a stored absolute image path to a local dataset root.

    The precomputed rips_*.csv dumps store absolute image paths from the machine
    that generated them. `path_map` is an ordered list of (segment, local_root)
    rules (see config.DATASET_PATH_MAP). For the first rule whose `segment`
    appears as a path component in `stored_path`, everything AFTER that segment
    is re-rooted under `local_root`. If no rule matches, the path is returned
    unchanged.

    Example:
        stored : /Users/x/LabeledDataset/LabeledRICO/Settings screen/foo.jpg
        rule   : ("LabeledRICO", "/repo/data/RICO")
        result : /repo/data/RICO/Settings screen/foo.jpg
    """
    parts = str(stored_path).replace("\\", "/").split("/")
    for segment, local_root in path_map:
        if segment in parts:
            idx = parts.index(segment)
            return os.path.join(local_root, *parts[idx + 1:])
    return str(stored_path)


def makeList(inlst):
    """Parse an embedding that was serialized into a CSV as a stringified
    tensor/list (e.g. "tensor([0.12, -0.03, ...])") back into a list of floats.
    """
    strLst = str(inlst)
    strLst = strLst.strip('tensor(')
    strLst = strLst.strip(')')
    strLst = strLst.strip('(')
    strLst = strLst.split(' ')
    embed = []
    for i in strLst:
        if len(i) > 2:
            number = i.strip('\n')
            number = number.strip(', ')
            number = number.strip('[')
            number = number.strip(']')
            if len(number) > 2:
                add = float(number)
                embed.append(add)
    return embed
