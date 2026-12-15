"""Module 2: Create EDA image files for salary prediction."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def prepare_chart_data(path):
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")
    required = {"age", "department", "job_title", "years_of_experience", "salary"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = data.drop_duplicates().copy()
    for column in ["age", "years_of_experience", "salary"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["salary"])
    data = data[data["salary"] > 0]
    if data.empty:
        raise ValueError("No valid salaries for charts")
    return data


def save_charts(data, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(data["salary"] / 100000, bins=12, edgecolor="white")
    ax.set(title="Salary distribution (synthetic)", xlabel="Annual salary (lakh INR)", ylabel="Count")
    fig.tight_layout()
    fig.savefig(output_dir / "salary_distribution.svg")
    plt.close(fig)

    averages = data.groupby("department")["salary"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(averages.index, averages / 100000)
    ax.set(title="Average salary by department (synthetic)", xlabel="Annual salary (lakh INR)")
    fig.tight_layout()
    fig.savefig(output_dir / "salary_by_department.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(data["years_of_experience"], data["salary"] / 100000, alpha=0.6)
    ax.set(title="Experience vs salary (synthetic)", xlabel="Years of experience", ylabel="Annual salary (lakh INR)")
    fig.tight_layout()
    fig.savefig(output_dir / "experience_vs_salary.svg")
    plt.close(fig)

    columns = ["age", "years_of_experience", "salary"]
    corr = data[columns].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    labels = ["Age", "Experience", "Salary"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    for row in range(3):
        for col in range(3):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center")
    ax.set_title("Correlation heatmap (synthetic)")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.svg")
    plt.close(fig)
    return sorted(output_dir.glob("*.svg"))


def main():
    parser = argparse.ArgumentParser(description="Save EDA charts as SVG images")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "sample_employees.csv"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "images"))
    args = parser.parse_args()
    try:
        files = save_charts(prepare_chart_data(args.dataset), args.output)
        print(f"Saved {len(files)} graphs:")
        for file in files:
            print(file)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"EDA graphs failed: {exc}\n")


if __name__ == "__main__":
    main()
