import pandas as pd

class DatasetExplorer:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)

    def explore(self):
        print("Columns:\n", self.df.columns)
        print("\nSample rows:\n", self.df.head())
        print("\nMissing values:\n", self.df.isnull().sum())


if __name__ == "__main__":
    explorer = DatasetExplorer(r"E:\new projects\Finetuning -Gaming Q&A\data\raw\Video Games Data.csv")
    explorer.explore()
