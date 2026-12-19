"""Print the real layout of a downloaded dataset:  python scripts/inspect_dataset.py data/fibsem"""
import sys
sys.path.insert(0, ".")
from src.data_loader.inspect_tree import summarise_tree
print(summarise_tree(sys.argv[1]))
