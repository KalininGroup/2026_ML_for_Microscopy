"""Small display helpers. The numerical modules also work without a notebook."""

from pathlib import Path
from IPython.display import HTML, display
from .figures import export


class Report:
    def __init__(self, root="outputs"):
        self.tables = Path(root) / "tables"
        self.figures = Path(root) / "figures"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)

    def save(self, name, df, index=False):
        df.to_csv(self.tables / (name + ".csv"), index=index, float_format="%.13g")
        return df

    def chart(self, name, fig, width=1000, vector=True):
        export(fig, self.figures, name, width, vector=vector)


def show(df, digits=2, index=False):
    """Readable tables with full precision retained in the saved CSVs."""

    def fmt(x):
        if 0 < abs(x) < 10 ** (-digits) or abs(x) >= 1e5:
            return f"{x:.2e}"
        return f"{x:.{digits}f}"

    tab = df.to_html(
        index=index, na_rep="—", border=0, float_format=fmt, justify="left"
    )
    display(HTML('<div style="overflow-x:auto">' + tab + "</div>"))
