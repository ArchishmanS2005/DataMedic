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


def remove_cleaned_outlier_rows(row_ids_to_remove):
    """Remove selected original row IDs from the cleaned dataset."""
    row_ids = st.session_state["cleaned_row_ids"]
    row_ids_to_remove = set(row_ids_to_remove)
    keep_mask = [row_id not in row_ids_to_remove for row_id in row_ids]
    removed_count = len(row_ids) - sum(keep_mask)

    st.session_state["cleaned_dataset"] = (
        st.session_state["cleaned_dataset"].iloc[keep_mask].copy()
    )
    st.session_state["cleaned_row_ids"] = [
        row_id for row_id, keep in zip(row_ids, keep_mask) if keep
    ]
    st.session_state["outlier_removal_result"] = removed_count
    st.session_state["outlier_selection_generation"] += 1


def remove_selected_outliers(selection_key):
    """Remove the row IDs selected in the outlier-management widget."""
    remove_cleaned_outlier_rows(st.session_state.get(selection_key, []))


def remove_all_outliers():
    """Remove all detected outlier row IDs from the cleaned dataset."""
    remove_cleaned_outlier_rows(
        st.session_state.get("anomaly_outlier_ids", [])
    )


if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    cleaning_source_key = (
        getattr(uploaded_file, "name", "uploaded_dataset"),
        getattr(uploaded_file, "size", 0),
        int(pd.util.hash_pandas_object(df, index=True).sum()),
    )

    if (
        "cleaned_dataset" not in st.session_state
        or st.session_state.get("cleaned_dataset_source") != cleaning_source_key
        or "cleaned_row_ids" not in st.session_state
    ):
        st.session_state["cleaned_dataset"] = df.copy()
        st.session_state["cleaned_row_ids"] = list(range(1, len(df) + 1))
        st.session_state["cleaned_dataset_source"] = cleaning_source_key
        st.session_state["duplicate_cleaning_success"] = False
        st.session_state["missing_cleaning_success"] = False
        st.session_state["anomaly_assessment"] = None
        st.session_state["anomaly_result_key"] = None
        st.session_state["anomaly_outlier_ids"] = []
        st.session_state["outlier_removal_result"] = None
        st.session_state["outlier_selection_generation"] = (
            st.session_state.get("outlier_selection_generation", 0) + 1
        )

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
        "based on completeness and uniqueness. Its focus on multiple quality "
        "dimensions is motivated by data-quality research, including Wang and "
        "Strong (1996) and Pipino et al. (2002), but the formula and equal weighting "
        "are DataMedic design choices and have not been empirically validated."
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
        st.session_state["anomaly_result_key"] = None
        st.session_state["anomaly_outlier_ids"] = []
        st.info("Insufficient numerical data: no numerical columns are available for outlier detection.")
    else:
        selected_columns = st.multiselect(
            "Select numerical columns to analyse",
            options=numerical_columns,
            default=numerical_columns,
        )

        if not selected_columns:
            st.session_state["anomaly_assessment"] = None
            st.session_state["anomaly_result_key"] = None
            st.session_state["anomaly_outlier_ids"] = []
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
                st.session_state["anomaly_result_key"] = None
                st.session_state["anomaly_outlier_ids"] = []
                st.info("Insufficient numerical data: the selected columns contain no usable values.")
            elif len(analysis_data) < 2:
                st.session_state["anomaly_assessment"] = None
                st.session_state["anomaly_result_key"] = None
                st.session_state["anomaly_outlier_ids"] = []
                st.info("Insufficient numerical data: at least two records are required.")
            else:
                analysis_data = analysis_data.fillna(analysis_data.median(numeric_only=True))

                if analysis_data.isna().any().any():
                    st.session_state["anomaly_assessment"] = None
                    st.session_state["anomaly_result_key"] = None
                    st.session_state["anomaly_outlier_ids"] = []
                    st.info("Insufficient numerical data: missing values could not be resolved safely.")
                else:
                    result_key = (
                        cleaning_source_key,
                        tuple(selected_columns),
                        contamination,
                    )

                    if st.session_state.get("anomaly_result_key") != result_key:
                        model = IsolationForest(
                            contamination=contamination,
                            random_state=42,
                            n_jobs=1,
                        )

                        predictions = model.fit_predict(analysis_data)
                        outlier_positions = np.flatnonzero(
                            predictions == -1
                        ).tolist()
                        st.session_state["anomaly_result_key"] = result_key
                        st.session_state["anomaly_outlier_ids"] = [
                            position + 1 for position in outlier_positions
                        ]
                        st.session_state["outlier_selection_generation"] += 1
                        st.session_state["outlier_removal_result"] = None
                        st.session_state["anomaly_assessment"] = {
                            "records_analysed": len(predictions),
                            "potential_outliers": len(outlier_positions),
                            "outlier_percentage": (
                                len(outlier_positions) / len(predictions)
                            ) * 100,
                        }

                    labelled_records = df.copy()
                    outlier_ids = st.session_state["anomaly_outlier_ids"]

                    outlier_count = len(outlier_ids)
                    outlier_percentage = (
                        outlier_count / st.session_state["anomaly_assessment"][
                            "records_analysed"
                        ]
                    ) * 100

                    metric_col1, metric_col2, metric_col3 = st.columns(3)

                    with metric_col1:
                        st.metric(
                            "Total Records Analysed",
                            st.session_state["anomaly_assessment"][
                                "records_analysed"
                            ],
                        )

                    with metric_col2:
                        st.metric("Potential Outliers", outlier_count)

                    with metric_col3:
                        st.metric("Potential Outliers (%)", f"{outlier_percentage:.2f}%")

                    detected_outliers = labelled_records.iloc[
                        [row_id - 1 for row_id in outlier_ids]
                    ].copy()

                    if detected_outliers.empty:
                        st.info("No potential outliers detected in the selected data.")
                    else:
                        detected_outliers["Outlier Status"] = "Potential Outlier"
                        row_id_column = "DataMedic Row ID"
                        while row_id_column in detected_outliers.columns:
                            row_id_column += " (DataMedic)"
                        detected_outliers.insert(
                            0,
                            row_id_column,
                            outlier_ids,
                        )
                        st.dataframe(
                            detected_outliers,
                            use_container_width=True,
                        )

    # Outlier Management
    st.markdown("### Outlier Management")
    st.warning(
        "Potential outliers are not necessarily erroneous records. "
        "Review each record before removing it."
    )

    outlier_ids = st.session_state.get("anomaly_outlier_ids", [])
    if outlier_ids:
        selection_generation = st.session_state[
            "outlier_selection_generation"
        ]
        selection_key = (
            f"selected_outlier_row_ids_{selection_generation}"
        )
        selected_outlier_ids = st.multiselect(
            "Select individual potential outlier rows to remove "
            "(Row IDs are stable and 1-based)",
            options=outlier_ids,
            format_func=lambda row_id: f"Row {row_id}",
            key=selection_key,
        )

        selected_col, all_col = st.columns(2)
        with selected_col:
            st.button(
                "Remove Selected Outliers",
                on_click=remove_selected_outliers,
                args=(selection_key,),
                disabled=not selected_outlier_ids,
            )
        with all_col:
            st.button(
                "Remove All Detected Outliers",
                on_click=remove_all_outliers,
            )

        removal_result = st.session_state.get("outlier_removal_result")
        if removal_result is not None:
            st.success(
                f"Removed {removal_result} outlier "
                f"{'row' if removal_result == 1 else 'rows'} from the cleaned dataset."
            )
    else:
        st.info("No potential outliers are available to manage.")

    # Data Cleaning Operations
    st.subheader("Data Cleaning Operations")

    # Remove Duplicate Rows
    st.markdown("### Remove Duplicate Rows")

    duplicate_rows_detected = int(
        st.session_state["cleaned_dataset"].duplicated().sum()
    )
    st.metric("Duplicate Rows Detected", duplicate_rows_detected)

    if st.button("Remove Duplicate Rows"):
        working_dataset = st.session_state["cleaned_dataset"].copy()
        keep_mask = ~working_dataset.duplicated().to_numpy()
        st.session_state["cleaned_dataset"] = (
            working_dataset.iloc[keep_mask].copy()
        )
        st.session_state["cleaned_row_ids"] = [
            row_id
            for row_id, keep in zip(
                st.session_state["cleaned_row_ids"],
                keep_mask,
            )
            if keep
        ]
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

    st.subheader("Methodology & Research References")

    with st.expander("Open methodology and references", expanded=False):
        st.markdown("#### Missing Value Analysis and Imputation")
        st.write(
            "DataMedic uses `DataFrame.isna()` to mark missing cells and counts them "
            "by column. Pandas treats values such as `NaN`, `None`, and `NaT` as "
            "missing; empty strings and infinity are not missing values by default."
        )
        st.write(
            "For supported columns with missing values, the selected numerical "
            "strategy fills gaps with that column's mean (arithmetic average) or "
            "median (middle value). Categorical columns with supported object, "
            "category, or boolean types use the most frequent value (mode); if modes "
            "tie, the first value returned by Pandas is used. Columns that are "
            "entirely missing or have unsupported types are skipped."
        )
        st.markdown(
            "**Official documentation:** "
            "[Pandas `isna`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.isna.html), "
            "[`fillna`](https://pandas.pydata.org/docs/reference/api/pandas.Series.fillna.html), "
            "[`mean`](https://pandas.pydata.org/docs/reference/api/pandas.Series.mean.html), "
            "[`median`](https://pandas.pydata.org/docs/reference/api/pandas.Series.median.html), "
            "[`mode`](https://pandas.pydata.org/docs/reference/api/pandas.Series.mode.html)."
        )

        st.markdown("#### Duplicate Detection")
        st.write(
            "Rows are duplicates when all column values match. `DataFrame.duplicated()` "
            "keeps the first occurrence by default and marks later copies; the duplicate "
            "preview uses `keep=False` to show every row in a duplicate group. "
            "**Remove Duplicate Rows** keeps the first copy in the cleaned working "
            "dataset. The original upload is not modified."
        )
        st.markdown(
            "**Official documentation:** "
            "[Pandas `DataFrame.duplicated`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.duplicated.html) "
            "and [`DataFrame.iloc`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.iloc.html)."
        )

        st.markdown("#### Potential Outlier Detection")
        st.write(
            "Isolation Forest builds an ensemble of trees using random feature and "
            "split choices. Each tree partitions records until a record is isolated; "
            "unusual records tend to need fewer splits and therefore have shorter "
            "average paths through the trees. The `contamination` setting defines "
            "the score threshold used to label potential outliers."
        )
        st.write(
            "DataMedic fits the existing model on selected numerical columns. For "
            "that analysis only, infinities are treated as missing, all-missing "
            "features are dropped, and remaining gaps are filled with column medians. "
            "A flagged record is only a potential anomaly: unusual values can be "
            "valid in context and are not proof of an error."
        )
        st.write(
            "The outlier table shows stable 1-based row IDs. **Remove Selected "
            "Outliers** removes the selected IDs; **Remove All Detected Outliers** "
            "removes all currently detected IDs. Both act on the cleaned working "
            "dataset, preserve earlier cleaning, and leave the original upload intact."
        )
        st.markdown(
            "**Official documentation:** "
            "[Scikit-learn `IsolationForest`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html); "
            "Pandas [`replace`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.replace.html), "
            "[`dropna`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.dropna.html), "
            "and [`fillna`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.fillna.html)."
        )

        st.markdown("#### Data Quality Assessment")
        st.write(
            "**Completeness** is the percentage of non-missing cells: "
            "`(total cells - missing cells) / total cells * 100`. "
            "**Uniqueness** is the percentage of rows not marked as later duplicate "
            "copies: `(total rows - duplicate rows) / total rows * 100`. "
            "Each measure is 0 when its denominator is empty."
        )
        st.write(
            "The exact DataMedic score is "
            "`(Completeness + Uniqueness) / 2`, with both inputs expressed as "
            "percentages. Its displayed labels are Excellent (90-100), Good "
            "(75-<90), Needs Improvement (50-<75), and Poor (<50)."
        )
        st.warning(
            "This is a project-defined indicator, not a universal industry standard. "
            "The equal weighting and interpretation thresholds are design choices "
            "that have not been empirically validated. The score covers only "
            "completeness and duplicate-based uniqueness; it does not measure "
            "accuracy, consistency, validity, timeliness, or fitness for a specific "
            "use. Outlier results are reported separately and do not reduce the score."
        )

        st.markdown("#### Research References")
        st.markdown(
            "1. Wang, R. Y., & Strong, D. M. (1996). "
            "[Beyond Accuracy: What Data Quality Means to Data Consumers](https://doi.org/10.1080/07421222.1996.11518099). "
            "*Journal of Management Information Systems, 12*(4), 5-33."
        )
        st.markdown(
            "2. Pipino, L. L., Lee, Y. W., & Wang, R. Y. (2002). "
            "[Data Quality Assessment](https://doi.org/10.1145/505248.506010). "
            "*Communications of the ACM, 45*(4), 211-218."
        )
        st.markdown(
            "3. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). "
            "[Isolation Forest](https://doi.org/10.1109/ICDM.2008.17). "
            "*Proceedings of the Eighth IEEE International Conference on Data Mining*, "
            "413-422."
        )
        st.markdown(
            "**Interface documentation:** "
            "[Streamlit `st.expander`](https://docs.streamlit.io/develop/api-reference/layout/st.expander)."
        )