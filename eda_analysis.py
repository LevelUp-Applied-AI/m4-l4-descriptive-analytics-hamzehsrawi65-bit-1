import os
import math
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, chi2_contingency


OUTPUT_DIR = "output"
DATA_PATH = "data/student_performance.csv"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def inspect_data(df):
    print("Shape:", df.shape)
    print("\nInfo:")
    df.info()
    print("\nHead:")
    print(df.head())
    print("\nDescribe:")
    print(df.describe(include="all"))


def write_data_profile(df, file_path=os.path.join(OUTPUT_DIR, "data_profile.txt")):
    missing_counts = df.isnull().sum()
    missing_percent = (missing_counts / len(df)) * 100

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("DATA PROFILE\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Shape: {df.shape}\n\n")

        f.write("Columns:\n")
        for col in df.columns:
            f.write(f"- {col}\n")
        f.write("\n")

        f.write("Data Types:\n")
        f.write(df.dtypes.to_string())
        f.write("\n\n")

        f.write("Missing Values (Before Cleaning):\n")
        for col in df.columns:
            f.write(
                f"{col}: {missing_counts[col]} missing "
                f"({missing_percent[col]:.2f}%)\n"
            )

        f.write("\nHandling Decisions:\n")
        f.write(
            "- commute_minutes: filled missing values with median because it is a numeric column "
            "with about 9% missing values, and median is robust to outliers.\n"
        )
        f.write(
            "- scholarship: filled missing values with 'None' because it is a categorical column "
            "and missing likely represents no scholarship / unknown scholarship category.\n"
        )
        f.write("- study_hours_weekly: no missing values found in this dataset instance.\n")
        f.write("- All other columns: no missing values found.\n")


def clean_data(df):
    cleaned_df = df.copy()

    commute_median = cleaned_df["commute_minutes"].median()
    cleaned_df["commute_minutes"] = cleaned_df["commute_minutes"].fillna(commute_median)

    cleaned_df["scholarship"] = cleaned_df["scholarship"].fillna("None")

    return cleaned_df


def save_histogram(df, column, filename, title):
    plt.figure(figsize=(8, 5))
    sns.histplot(df[column], kde=True)
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def save_boxplot(df, x_col, y_col, filename, title):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=x_col, y=y_col, data=df)
    plt.title(title)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def save_countplot(df, column, filename, title):
    plt.figure(figsize=(10, 6))
    sns.countplot(x=column, data=df, order=df[column].value_counts().index)
    plt.title(title)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def create_distribution_plots(df):
    save_histogram(df, "gpa", "gpa_distribution.png", "GPA Distribution")
    save_histogram(
        df,
        "study_hours_weekly",
        "study_hours_distribution.png",
        "Study Hours Weekly Distribution"
    )
    save_histogram(
        df,
        "attendance_pct",
        "attendance_distribution.png",
        "Attendance Percentage Distribution"
    )

    save_boxplot(
        df,
        "department",
        "gpa",
        "gpa_by_department.png",
        "GPA by Department"
    )

    save_countplot(
        df,
        "scholarship",
        "scholarship_distribution.png",
        "Scholarship Distribution"
    )


def correlation_analysis(df):
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    corr_matrix = numeric_df.corr(method="pearson")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close()

    corr_pairs = []
    cols = corr_matrix.columns.tolist()

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            col1 = cols[i]
            col2 = cols[j]
            corr_value = corr_matrix.loc[col1, col2]
            corr_pairs.append((col1, col2, corr_value, abs(corr_value)))

    corr_pairs = sorted(corr_pairs, key=lambda x: x[3], reverse=True)
    top_two = corr_pairs[:2]

    for idx, (col1, col2, corr_value, _) in enumerate(top_two, start=1):
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x=col1, y=col2, data=df)
        plt.title(f"Scatter Plot {idx}: {col1} vs {col2} (r={corr_value:.2f})")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"scatter_{idx}_{col1}_vs_{col2}.png"))
        plt.close()

    return corr_matrix, top_two


def cohen_d(group1, group2):
    n1 = len(group1)
    n2 = len(group2)

    std1 = group1.std(ddof=1)
    std2 = group2.std(ddof=1)

    pooled_std = math.sqrt(
        ((n1 - 1) * (std1 ** 2) + (n2 - 1) * (std2 ** 2)) / (n1 + n2 - 2)
    )

    if pooled_std == 0:
        return 0.0

    d = (group1.mean() - group2.mean()) / pooled_std
    return d


def hypothesis_test_internship_gpa(df):
    internship_yes = df[df["has_internship"] == "Yes"]["gpa"]
    internship_no = df[df["has_internship"] == "No"]["gpa"]

    t_stat, p_value = ttest_ind(internship_yes, internship_no, equal_var=False)
    effect_size = cohen_d(internship_yes, internship_no)

    result = {
        "hypothesis": "Students with internships have a higher GPA than students without internships.",
        "test": "Independent samples t-test",
        "t_statistic": t_stat,
        "p_value": p_value,
        "mean_yes": internship_yes.mean(),
        "mean_no": internship_no.mean(),
        "cohens_d": effect_size,
    }

    return result


def hypothesis_test_scholarship_department(df):
    contingency_table = pd.crosstab(df["department"], df["scholarship"])
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)

    result = {
        "hypothesis": "Scholarship status is associated with department.",
        "test": "Chi-square test of independence",
        "chi2_statistic": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,
        "contingency_table": contingency_table,
    }

    return result


def interpret_p_value(p_value):
    if p_value < 0.05:
        return "The result is statistically significant at alpha = 0.05."
    return "The result is not statistically significant at alpha = 0.05."


def interpret_effect_size(d):
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    return "large"


def print_test_results(t_test_result, chi_square_result):
    print("\n" + "=" * 60)
    print("HYPOTHESIS TEST RESULTS")
    print("=" * 60)

    print("\nHypothesis 1:")
    print(t_test_result["hypothesis"])
    print(f"Test Used: {t_test_result['test']}")
    print(f"Mean GPA (Internship = Yes): {t_test_result['mean_yes']:.4f}")
    print(f"Mean GPA (Internship = No):  {t_test_result['mean_no']:.4f}")
    print(f"t-statistic: {t_test_result['t_statistic']:.4f}")
    print(f"p-value: {t_test_result['p_value']:.6f}")
    print(f"Cohen's d: {t_test_result['cohens_d']:.4f}")
    print(interpret_p_value(t_test_result["p_value"]))
    print(f"Effect size interpretation: {interpret_effect_size(t_test_result['cohens_d'])}")

    print("\nHypothesis 2:")
    print(chi_square_result["hypothesis"])
    print(f"Test Used: {chi_square_result['test']}")
    print(f"Chi-square statistic: {chi_square_result['chi2_statistic']:.4f}")
    print(f"p-value: {chi_square_result['p_value']:.6f}")
    print(f"Degrees of freedom: {chi_square_result['degrees_of_freedom']}")
    print(interpret_p_value(chi_square_result["p_value"]))


def write_findings_report(df, corr_matrix, top_two_pairs, t_test_result, chi_square_result):
    gpa_skew = df["gpa"].skew()
    study_hours_skew = df["study_hours_weekly"].skew()
    attendance_skew = df["attendance_pct"].skew()

    with open("FINDINGS.md", "w", encoding="utf-8") as f:
        f.write("# FINDINGS REPORT\n\n")

        f.write("## 1. Dataset Description\n")
        f.write(f"- Shape: {df.shape[0]} rows and {df.shape[1]} columns.\n")
        f.write("- Columns: student_id, department, semester, course_load, study_hours_weekly, gpa, attendance_pct, has_internship, commute_minutes, scholarship.\n")
        f.write("- Data quality issues:\n")
        f.write("  - commute_minutes had missing values and was imputed using the median.\n")
        f.write("  - scholarship had missing values and was filled with 'None'.\n")
        f.write("  - See `output/data_profile.txt` for full details.\n\n")

        f.write("## 2. Key Distribution Findings\n")
        f.write(f"- GPA skewness: {gpa_skew:.4f}\n")
        f.write(f"- Study hours weekly skewness: {study_hours_skew:.4f}\n")
        f.write(f"- Attendance percentage skewness: {attendance_skew:.4f}\n")
        f.write("- Distribution files created:\n")
        f.write("  - `output/gpa_distribution.png`\n")
        f.write("  - `output/study_hours_distribution.png`\n")
        f.write("  - `output/attendance_distribution.png`\n")
        f.write("  - `output/gpa_by_department.png`\n")
        f.write("  - `output/scholarship_distribution.png`\n\n")

        f.write("## 3. Notable Correlations\n")
        f.write("- Correlation heatmap saved to `output/correlation_heatmap.png`.\n")
        for i, (col1, col2, corr_value, _) in enumerate(top_two_pairs, start=1):
            f.write(
                f"- Top pair {i}: `{col1}` and `{col2}` with correlation = {corr_value:.4f}. "
                f"Scatter plot saved to `output/scatter_{i}_{col1}_vs_{col2}.png`.\n"
            )
        f.write("- Note: correlation does not imply causation.\n\n")

        f.write("## 4. Hypothesis Test Results\n")
        f.write("### Hypothesis 1\n")
        f.write(f"- Hypothesis: {t_test_result['hypothesis']}\n")
        f.write(f"- Test used: {t_test_result['test']}\n")
        f.write(f"- Mean GPA (Internship = Yes): {t_test_result['mean_yes']:.4f}\n")
        f.write(f"- Mean GPA (Internship = No): {t_test_result['mean_no']:.4f}\n")
        f.write(f"- t-statistic: {t_test_result['t_statistic']:.4f}\n")
        f.write(f"- p-value: {t_test_result['p_value']:.6f}\n")
        f.write(f"- Cohen's d: {t_test_result['cohens_d']:.4f}\n")
        f.write(f"- Interpretation: {interpret_p_value(t_test_result['p_value'])}\n")
        f.write(f"- Practical significance: {interpret_effect_size(t_test_result['cohens_d'])} effect.\n\n")

        f.write("### Hypothesis 2\n")
        f.write(f"- Hypothesis: {chi_square_result['hypothesis']}\n")
        f.write(f"- Test used: {chi_square_result['test']}\n")
        f.write(f"- Chi-square statistic: {chi_square_result['chi2_statistic']:.4f}\n")
        f.write(f"- p-value: {chi_square_result['p_value']:.6f}\n")
        f.write(f"- Degrees of freedom: {chi_square_result['degrees_of_freedom']}\n")
        f.write(f"- Interpretation: {interpret_p_value(chi_square_result['p_value'])}\n\n")

        f.write("## 5. Actionable Recommendations\n")
        f.write("1. Expand internship opportunities if the internship GPA difference is statistically significant, because the analysis suggests better academic outcomes for students involved in internships.\n")
        f.write("2. Provide targeted academic support for departments that show lower GPA distributions or wider variability in the box plot.\n")
        f.write("3. Monitor study-hours and attendance-related support programs, because these variables may show meaningful relationships with GPA and student performance.\n")


def main():
    ensure_output_dir()

    df = load_data()
    inspect_data(df)

    write_data_profile(df)

    cleaned_df = clean_data(df)

    create_distribution_plots(cleaned_df)

    corr_matrix, top_two_pairs = correlation_analysis(cleaned_df)

    t_test_result = hypothesis_test_internship_gpa(cleaned_df)
    chi_square_result = hypothesis_test_scholarship_department(cleaned_df)

    print_test_results(t_test_result, chi_square_result)

    write_findings_report(
        cleaned_df,
        corr_matrix,
        top_two_pairs,
        t_test_result,
        chi_square_result
    )

    print("\nAll analysis files were generated successfully in the output folder.")
    print("FINDINGS.md has also been created.")


if __name__ == "__main__":
    main()