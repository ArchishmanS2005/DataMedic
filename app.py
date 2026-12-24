import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="DataMedic",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 DataMedic")
st.subheader("Intelligent Data Quality Assessment Platform")

st.write(
    "Upload your dataset to analyse its quality "
    "and identify potential data issues."
)

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

def calculate_completeness(dataframe):
    """Calculate the percentage of non-missing cells."""
    total_cells = dataframe.shape[0] * dataframe.shape[1]
    if total_cells == 0:
        return 0.0

    missing_cells = int(dataframe.isna().sum().sum())
    return ((total_cells - missing_cells) / total_cells) * 100


def calculate_uniqueness(dataframe):
    """Calculate the percentage of rows that are not duplicates."""
    total_rows = len(dataframe)
    if total_rows == 0:
        return 0.0

    duplicate_rows = int(dataframe.duplicated().sum())
    return ((total_rows - duplicate_rows) / total_rows) * 100


def calculate_quality_score(completeness, uniqueness):
    """Calculate the project-defined equal-weight composite score."""
    return (completeness + uniqueness) / 2


def interpret_quality_score(score):
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 50:
        return "Needs Improvement"
    return "Poor"

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Rows", df.shape[0])

    with col2:
        st.metric("Total Columns", df.shape[1])

    with col3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    # Data Quality Assessment Dashboard
    st.subheader("Data Quality Assessment")

    original_completeness = calculate_completeness(df)
    original_uniqueness = calculate_uniqueness(df)
    original_score = calculate_quality_score(
        original_completeness,
        original_uniqueness,
    )

    cleaned_dataset = st.session_state.get("cleaned_dataset", df.copy())
    cleaned_completeness = calculate_completeness(cleaned_dataset)
    cleaned_uniqueness = calculate_uniqueness(cleaned_dataset)
    cleaned_score = calculate_quality_score(
        cleaned_completeness,
        cleaned_uniqueness,
    )

    st.markdown("### Overall Data Quality Score")

    score_col1, score_col2, score_col3 = st.columns(3)

    with score_col1:
        st.metric(
            "Cleaned Dataset Score",
            f"{cleaned_score:.2f} / 100",
            delta=f"{interpret_quality_score(cleaned_score)}",
        )

    with score_col2:
        st.metric("Completeness", f"{cleaned_completeness:.2f}%")

    with score_col3:
        st.metric("Uniqueness", f"{cleaned_uniqueness:.2f}%")

    st.progress(min(max(cleaned_score / 100, 0.0), 1.0))
    st.caption(
        f"Interpretation: {interpret_quality_score(cleaned_score)}"
    )

    assessment_col1, assessment_col2 = st.columns(2)

    with assessment_col1:
        st.markdown("#### Original Dataset Quality")
        st.metric("Completeness", f"{original_completeness:.2f}%")
        st.metric("Uniqueness", f"{original_uniqueness:.2f}%")
        st.metric("Overall Score", f"{original_score:.2f} / 100")

    with assessment_col2:
        st.markdown("#### Cleaned Dataset Quality")
        st.metric("Completeness", f"{cleaned_completeness:.2f}%")
        st.metric("Uniqueness", f"{cleaned_uniqueness:.2f}%")
        st.metric("Overall Score", f"{cleaned_score:.2f} / 100")

    st.markdown("#### Anomaly Assessment")

    anomaly_assessment = st.session_state.get("anomaly_assessment")

    if anomaly_assessment is None:
        st.info("Anomaly assessment not available")
    else:
        anomaly_col1, anomaly_col2, anomaly_col3 = st.columns(3)

        with anomaly_col1:
            st.metric(
                "Total Records Analysed",
                anomaly_assessment["records_analysed"],
            )

        with anomaly_col2:
            st.metric(
                "Potential Outlier Count",
                anomaly_assessment["potential_outliers"],
            )

        with anomaly_col3:
            st.metric(
                "Potential Outlier Percentage",
                f"{anomaly_assessment['outlier_percentage']:.2f}%",
            )

    st.caption(
        "An unusual observation is not necessarily an incorrect record. "
        "Anomaly assessment is reported separately and is not subtracted "
        "from the Data Quality Score."
    )

    st.caption(
        "Cleaning may improve completeness and uniqueness, but it does not "
        "necessarily improve every aspect of data quality."
    )

    st.markdown(
        "The DataMedic Data Quality Score is a project-defined composite indicator "
        "based on completeness and uniqueness. Its multidimensional approach is "
        "informed by established data-quality research, including Wang and Strong "
        "(1996), Pipino et al. (2002), and research on data-quality metric "
        "requirements by Heinrich et al. (2018). The selected equal weighting is "
        "an initial design decision and has not yet been empirically validated."
    )

    st.subheader("Data Quality Analysis")

    # Missing Value Analysis
    missing_counts = df.isna().sum()
    missing_percentages = (missing_counts / len(df) * 100).round(2)
    missing_summary = pd.DataFrame({
        "Column Name": df.columns,
        "Missing Value Count": missing_counts.values,
        "Missing Percentage": missing_percentages.values,
    })

    st.markdown("### Missing Value Analysis")

    def highlight_missing_columns(row):
        if row["Missing Value Count"] > 0:
            return ["background-color: rgba(255, 193, 7, 0.25)"] * len(row)
        return [""] * len(row)

    styled_missing_summary = missing_summary.style.apply(
        highlight_missing_columns,
        axis=1,
    ).format({"Missing Percentage": "{:.2f}%"})

    st.dataframe(styled_missing_summary, use_container_width=True)

    if missing_counts.sum() == 0:
        st.info("No missing values found in the dataset.")

    # Duplicate Detection
    st.markdown("### Duplicate Detection")
    duplicate_count = int(df.duplicated().sum())

    st.metric("Duplicate Rows", duplicate_count)

    if duplicate_count > 0:
        duplicate_rows = df[df.duplicated(keep=False)]
        st.dataframe(duplicate_rows, use_container_width=True)
    else:
        st.info("No duplicate rows found in the dataset.")

    # Outlier Detection
    st.subheader("Outlier Detection")

    numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numerical_columns:
        st.session_state["anomaly_assessment"] = None
        st.info("Insufficient numerical data: no numerical columns are available for outlier detection.")
    else:
        selected_columns = st.multiselect(
            "Select numerical columns to analyse",
            options=numerical_columns,
            default=numerical_columns,
        )

        if not selected_columns:
            st.session_state["anomaly_assessment"] = None
            st.info("Select at least one numerical column to run outlier detection.")
        else:
            contamination = st.slider(
                "Contamination",
                min_value=0.01,
                max_value=0.50,
                value=0.05,
                step=0.01,
            )

            analysis_data = df[selected_columns].replace([np.inf, -np.inf], np.nan).copy()
            analysis_data = analysis_data.dropna(axis=1, how="all")

            if analysis_data.shape[1] == 0:
                st.session_state["anomaly_assessment"] = None
                st.info("Insufficient numerical data: the selected columns contain no usable values.")
            elif len(analysis_data) < 2:
                st.session_state["anomaly_assessment"] = None
                st.info("Insufficient numerical data: at least two records are required.")
            else:
                analysis_data = analysis_data.fillna(analysis_data.median(numeric_only=True))

                if analysis_data.isna().any().any():
                    st.info("Insufficient numerical data: missing values could not be resolved safely.")
                else:
                    model = IsolationForest(
                        contamination=contamination,
                        random_state=42,
                        n_jobs=1,
                    )

                    predictions = model.fit_predict(analysis_data)

                    st.session_state["anomaly_assessment"] = {
                        "records_analysed": len(predictions),
                        "potential_outliers": int((predictions == -1).sum()),
                        "outlier_percentage": (
                            int((predictions == -1).sum()) / len(predictions)
                        ) * 100,
                    }

                    labelled_records = df.copy()
                    labelled_records["Outlier Status"] = [
                        "Potential Outlier" if prediction == -1 else "Normal"
                        for prediction in predictions
                    ]

                    outlier_count = int((predictions == -1).sum())
                    outlier_percentage = (outlier_count / len(predictions)) * 100

                    metric_col1, metric_col2, metric_col3 = st.columns(3)

                    with metric_col1:
                        st.metric("Total Records Analysed", len(predictions))

                    with metric_col2:
                        st.metric("Potential Outliers", outlier_count)

                    with metric_col3:
                        st.metric("Potential Outliers (%)", f"{outlier_percentage:.2f}%")

                    detected_outliers = labelled_records[predictions == -1]

                    if detected_outliers.empty:
                        st.info("No potential outliers detected in the selected data.")
                    else:
                        st.dataframe(detected_outliers, use_container_width=True)

    # Data Cleaning Operations
    st.subheader("Data Cleaning Operations")

    cleaning_source_key = (
        getattr(uploaded_file, "name", "uploaded_dataset"),
        getattr(uploaded_file, "size", 0),
        int(pd.util.hash_pandas_object(df, index=True).sum()),
    )

    if (
        "cleaned_dataset" not in st.session_state
        or st.session_state.get("cleaned_dataset_source") != cleaning_source_key
    ):
        st.session_state["cleaned_dataset"] = df.copy()
        st.session_state["cleaned_dataset_source"] = cleaning_source_key
        st.session_state["duplicate_cleaning_success"] = False
        st.session_state["missing_cleaning_success"] = False
        st.session_state["anomaly_assessment"] = None

    # Remove Duplicate Rows
    st.markdown("### Remove Duplicate Rows")

    duplicate_rows_detected = int(
        st.session_state["cleaned_dataset"].duplicated().sum()
    )
    st.metric("Duplicate Rows Detected", duplicate_rows_detected)

    if st.button("Remove Duplicate Rows"):
        working_dataset = st.session_state["cleaned_dataset"].copy()
        st.session_state["cleaned_dataset"] = working_dataset.drop_duplicates().copy()
        st.session_state["duplicate_cleaning_success"] = True
        st.session_state["missing_cleaning_success"] = False

    if st.session_state.get("duplicate_cleaning_success", False):
        st.success("Duplicate rows removed successfully!")

    # Missing Value Handling
    st.markdown("### Missing Value Handling")

    working_dataset = st.session_state["cleaned_dataset"]
    missing_counts = working_dataset.isna().sum()
    total_missing_values = int(missing_counts.sum())

    st.metric("Total Missing Values", total_missing_values)

    missing_summary = pd.DataFrame({
        "Column Name": working_dataset.columns,
        "Column Type": [
            "Numerical" if pd.api.types.is_numeric_dtype(dtype)
            else "Categorical" if (
                pd.api.types.is_object_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(dtype)
            )
            else "Unsupported"
            for dtype in working_dataset.dtypes
        ],
        "Missing Count": missing_counts.values,
        "Missing Percentage": (
            missing_counts / len(working_dataset) * 100
            if len(working_dataset) > 0
            else missing_counts * 0
        ).round(2).values,
    })

    st.dataframe(missing_summary, use_container_width=True)

    if total_missing_values == 0:
        st.info("No missing values exist in the cleaned dataset.")

    numerical_missing_columns = []
    categorical_missing_columns = []
    unsupported_missing_columns = []

    for column in working_dataset.columns:
        if missing_counts[column] == 0:
            continue

        if pd.api.types.is_numeric_dtype(working_dataset[column].dtype):
            numerical_missing_columns.append(column)
        elif (
            pd.api.types.is_object_dtype(working_dataset[column].dtype)
            or isinstance(working_dataset[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(working_dataset[column].dtype)
        ):
            categorical_missing_columns.append(column)
        else:
            unsupported_missing_columns.append(column)

    st.markdown("#### Numerical Columns")
    if numerical_missing_columns:
        st.write(
            "Columns with missing values: "
            + ", ".join(numerical_missing_columns)
        )
    else:
        st.caption("No numerical columns with missing values.")

    st.markdown("#### Categorical Columns")
    if categorical_missing_columns:
        st.write(
            "Columns with missing values: "
            + ", ".join(categorical_missing_columns)
        )
    else:
        st.caption("No categorical columns with missing values.")

    if unsupported_missing_columns:
        st.warning(
            "Unsupported columns with missing values will be skipped: "
            + ", ".join(unsupported_missing_columns)
        )

    numerical_strategy = st.selectbox(
        "Numerical column strategy",
        options=["Mean Imputation", "Median Imputation"],
        key="numerical_imputation_strategy",
    )

    categorical_strategy = st.selectbox(
        "Categorical column strategy",
        options=["Most Frequent Value (Mode) Imputation"],
        key="categorical_imputation_strategy",
    )

    if st.button("Handle Missing Values"):
        cleaning_dataset = st.session_state["cleaned_dataset"].copy()
        missing_before = int(cleaning_dataset.isna().sum().sum())
        skipped_columns = list(unsupported_missing_columns)

        for column in numerical_missing_columns:
            if missing_counts[column] >= len(cleaning_dataset):
                skipped_columns.append(column)
                continue

            if numerical_strategy == "Mean Imputation":
                fill_value = cleaning_dataset[column].mean()
            else:
                fill_value = cleaning_dataset[column].median()

            if pd.isna(fill_value):
                skipped_columns.append(column)
                continue

            cleaning_dataset[column] = cleaning_dataset[column].fillna(fill_value)

        for column in categorical_missing_columns:
            if missing_counts[column] >= len(cleaning_dataset):
                skipped_columns.append(column)
                continue

            mode_values = cleaning_dataset[column].mode(dropna=True)
            if mode_values.empty:
                skipped_columns.append(column)
                continue

            cleaning_dataset[column] = cleaning_dataset[column].fillna(
                mode_values.iloc[0]
            )

        missing_after = int(cleaning_dataset.isna().sum().sum())
        values_filled = missing_before - missing_after

        st.session_state["cleaned_dataset"] = cleaning_dataset
        st.session_state["missing_cleaning_success"] = True
        st.session_state["missing_before"] = missing_before
        st.session_state["missing_after"] = missing_after
        st.session_state["values_filled"] = values_filled
        st.session_state["skipped_columns"] = skipped_columns

    if st.session_state.get("missing_cleaning_success", False):
        st.success("Missing value handling completed!")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric(
                "Missing Values Before",
                st.session_state["missing_before"],
            )

        with result_col2:
            st.metric(
                "Missing Values After",
                st.session_state["missing_after"],
            )

        with result_col3:
            st.metric("Values Filled", st.session_state["values_filled"])

        skipped_columns = st.session_state.get("skipped_columns", [])
        if skipped_columns:
            st.warning(
                "Skipped 100% missing or unsupported columns: "
                + ", ".join(skipped_columns)
            )

    original_row_count = len(df)
    cleaned_row_count = len(st.session_state["cleaned_dataset"])

    count_col1, count_col2 = st.columns(2)

    with count_col1:
        st.metric("Original Row Count", original_row_count)

    with count_col2:
        st.metric("Cleaned Row Count", cleaned_row_count)

    st.markdown("### Cleaned Dataset Preview (First 10 Rows)")
    st.caption("This preview shows only 10 rows. The download contains the complete cleaned dataset.")
    st.dataframe(
        st.session_state["cleaned_dataset"].head(10),
        use_container_width=True,
    )

    # Download Cleaned CSV
    st.markdown("### Download Cleaned Dataset")

    cleaned_dataset = st.session_state["cleaned_dataset"]
    download_row_count = cleaned_dataset.shape[0]
    download_column_count = cleaned_dataset.shape[1]

    download_col1, download_col2 = st.columns(2)

    with download_col1:
        st.metric("Downloadable Dataset Rows", download_row_count)

    with download_col2:
        st.metric("Downloadable Dataset Columns", download_column_count)

    cleaned_csv = cleaned_dataset.to_csv(index=False)

    st.download_button(
        label="Download Cleaned CSV",
        data=cleaned_csv,
        file_name="DataMedic_Cleaned_Dataset.csv",
        mime="text/csv",
    )

    st.subheader("Methodology and Research References")

    with st.expander("Methodology and Research References", expanded=False):
        st.markdown("#### Missing Value Analysis")
        st.write(
            "Missing values are identified by checking each DataFrame cell with "
            "Pandas missing-value functions and summing the results by column. "
            "A value is counted as missing when Pandas identifies it as `NaN`, `NaT`, "
            "or another supported missing-value representation."
        )
        st.markdown(
            "**Software documentation:** "
            "[Pandas Working with Missing Data](https://pandas.pydata.org/docs/user_guide/missing_data.html)."
        )

        st.markdown("#### Missing Value Imputation")
        st.write(
            "DataMedic applies the selected strategy only to columns containing missing "
            "values. Numerical columns use a Pandas mean or median, while categorical "
            "columns use the most frequent value (mode). Columns that are 100% missing "
            "or unsupported are skipped rather than assigning an invented value. "
            "The implementation uses Pandas directly, not Scikit-learn's SimpleImputer."
        )
        st.markdown(
            "**Software documentation:** "
            "[Scikit-learn SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html)."
        )

        st.markdown("#### Duplicate Detection and Removal")
        st.write(
            "Pandas `duplicated()` marks repeated rows, while `drop_duplicates()` removes "
            "duplicates from a separate cleaned working copy. The original uploaded "
            "DataFrame remains unchanged."
        )
        st.markdown(
            "**Software documentation:** "
            "[Pandas duplicated](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.duplicated.html) · "
            "[Pandas drop_duplicates](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop_duplicates.html)."
        )

        st.markdown("#### Potential Outlier Detection")
        st.write(
            "Isolation Forest identifies records that are comparatively easy to isolate "
            "in random feature partitions. It supports selected numerical columns and "
            "reports potential outliers separately; an anomaly is not necessarily an "
            "incorrect or erroneous record."
        )
        st.markdown(
            "**Software documentation:** "
            "[Scikit-learn IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)."
        )
        st.markdown(
            "**Research reference:** Liu, F. T., Ting, K. M., and Zhou, Z.-H. (2008), "
            '"Isolation Forest," Eighth IEEE International Conference on Data Mining, pp. 413–422. '
            "[DOI: 10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)."
        )

        st.markdown("#### Data Quality Assessment")
        st.write(
            "Completeness represents the percentage of non-missing cells. Uniqueness "
            "represents the percentage of rows that are not duplicates. DataMedic then "
            "calculates an equal-weighted, project-defined composite score of "
            "(Completeness + Uniqueness) / 2. This formula is not proposed as a universal "
            "scientific formula or directly claimed as a formula proposed by the cited papers."
        )
        st.markdown(
            "**Research references:**"
        )
        st.markdown(
            "1. Wang, R. Y., and Strong, D. M. (1996), \"Beyond Accuracy: What Data Quality "
            "Means to Data Consumers,\" *Journal of Management Information Systems*. "
            "[DOI: 10.1080/07421222.1996.11518099](https://doi.org/10.1080/07421222.1996.11518099)."
        )
        st.markdown(
            "2. Pipino, L. L., Lee, Y. W., and Wang, R. Y. (2002), \"Data Quality Assessment,\" "
            "*Communications of the ACM*. "
            "[DOI: 10.1145/505248.506010](https://doi.org/10.1145/505248.506010)."
        )
        st.markdown(
            "3. Heinrich, B., Hristova, D., Klier, M., Schiller, A., and Szubartowicz, M. "
            "(2018), \"Requirements for Data Quality Metrics.\""
        )