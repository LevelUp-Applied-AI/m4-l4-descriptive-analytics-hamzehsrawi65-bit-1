# FINDINGS REPORT

## 1. Dataset Description
- Shape: 2000 rows and 10 columns.
- Columns: student_id, department, semester, course_load, study_hours_weekly, gpa, attendance_pct, has_internship, commute_minutes, scholarship.
- Data quality issues:
  - commute_minutes had missing values and was imputed using the median.
  - scholarship had missing values and was filled with 'None'.
  - See `output/data_profile.txt` for full details.

## 2. Key Distribution Findings
- GPA skewness: -0.0776
- Study hours weekly skewness: -0.0076
- Attendance percentage skewness: -0.1482
- Distribution files created:
  - `output/gpa_distribution.png`
  - `output/study_hours_distribution.png`
  - `output/attendance_distribution.png`
  - `output/gpa_by_department.png`
  - `output/scholarship_distribution.png`

## 3. Notable Correlations
- Correlation heatmap saved to `output/correlation_heatmap.png`.
- Top pair 1: `study_hours_weekly` and `gpa` with correlation = 0.6394. Scatter plot saved to `output/scatter_1_study_hours_weekly_vs_gpa.png`.
- Top pair 2: `gpa` and `attendance_pct` with correlation = 0.0408. Scatter plot saved to `output/scatter_2_gpa_vs_attendance_pct.png`.
- Note: correlation does not imply causation.

## 4. Hypothesis Test Results
### Hypothesis 1
- Hypothesis: Students with internships have a higher GPA than students without internships.
- Test used: Independent samples t-test
- Mean GPA (Internship = Yes): 2.9828
- Mean GPA (Internship = No): 2.7006
- t-statistic: 14.2288
- p-value: 0.000000
- Cohen's d: 0.6898
- Interpretation: The result is statistically significant at alpha = 0.05.
- Practical significance: medium effect.

### Hypothesis 2
- Hypothesis: Scholarship status is associated with department.
- Test used: Chi-square test of independence
- Chi-square statistic: 17.1358
- p-value: 0.376862
- Degrees of freedom: 16
- Interpretation: The result is not statistically significant at alpha = 0.05.

## 5. Actionable Recommendations
1. Expand internship opportunities if the internship GPA difference is statistically significant, because the analysis suggests better academic outcomes for students involved in internships.
2. Provide targeted academic support for departments that show lower GPA distributions or wider variability in the box plot.
3. Monitor study-hours and attendance-related support programs, because these variables may show meaningful relationships with GPA and student performance.
