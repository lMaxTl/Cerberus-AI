import marimo

__generated_with = "0.13.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import altair as alt
    import numpy as np
    from typing import List
    import arff
    import pandas as pd
    import marimo as mo

    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    return alt, arff, mo, np, pd


@app.cell
def _(arff, logger, pd):
    def load_arff_to_df(filepath: str) -> pd.DataFrame:
        """
        Loads an ARFF file into a pandas DataFrame with basic type inference and imputation.
        """
        try:
            with open(filepath, 'r') as f:
                arff_data = arff.load(f)

            attributes = arff_data['attributes']
            data = arff_data['data']
            col_names = [attr[0] for attr in attributes]
            df = pd.DataFrame(data, columns=col_names)

            for col, (attr_name, attr_type) in zip(df.columns, attributes):
                if isinstance(attr_type, str) and attr_type.lower() == 'numeric':
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                elif isinstance(attr_type, list):
                    df[col] = df[col].astype(str)

            if df.isnull().values.any():
                logger.warning(f"Missing values detected in {filepath}. Applying imputation.")
                for col in df.columns:
                    if df[col].isnull().any():
                        if pd.api.types.is_numeric_dtype(df[col]):
                            median_val = df[col].median()
                            df[col].fillna(median_val, inplace=True)
                        else:
                            mode_val = df[col].mode()[0]
                            df[col].fillna(mode_val, inplace=True)
            return df
        except FileNotFoundError:
            logger.error(f"ARFF file not found at {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading or parsing ARFF file {filepath}: {e}")
            raise

    return (load_arff_to_df,)


@app.cell
def _(load_arff_to_df):
    train_filepath = "/Users/maximeschwarzer/Documents/Master/Model-Stealing-Detection-Framework/data/ereno/train.arff"
    df_train_full = load_arff_to_df(train_filepath)
    return (df_train_full,)


@app.cell
def _(alt, df_train_full, mo):
    mo.md("## Verteilung der Klassen")
    class_dist = df_train_full['@class@'].value_counts().reset_index()
    class_dist.columns = ['Klasse', 'Anzahl']
    chart_class = alt.Chart(class_dist).mark_bar().encode(
        x='Klasse',
        y='Anzahl',
        color='Klasse'
    ).properties(
        title='Verteilung der Klassen im Datensatz'
    )
    mo.ui.altair_chart(chart_class)
    return


@app.cell
def _(alt, df_train_full, mo):
    mo.md("## Verteilung der Protokolle")
    protocol_dist = df_train_full['protocol'].value_counts().reset_index()
    protocol_dist.columns = ['Protokoll', 'Anzahl']
    chart_protocol = alt.Chart(protocol_dist).mark_bar().encode(
        x='Protokoll',
        y='Anzahl',
        color='Protokoll'
    ).properties(
        title='Verteilung der Protokolle (GOOSE vs. SV)'
    )
    mo.ui.altair_chart(chart_protocol)
    return


@app.cell
def _(df_train_full):
    df_sv = df_train_full[df_train_full['protocol'] == 'SV']
    df_goose = df_train_full[df_train_full['protocol'] == 'GOOSE']
    # analyze differences between SV and GOOSE

    return df_goose, df_sv


@app.cell
def _(df_goose, df_sv):
    # Check the shape of both DataFrames
    df_sv_shape = df_sv.shape
    df_goose_shape = df_goose.shape

    # Summary statistics for both DataFrames
    df_sv_summary = df_sv
    df_goose_summary = df_goose

    # Identifying common columns and their types
    common_columns = set(df_sv.columns).intersection(set(df_goose.columns))
    common_columns_types = {col: (df_sv[col].dtype, df_goose[col].dtype) for col in common_columns}

    result_summary = {
        "df_sv_shape": df_sv_shape,
        "df_goose_shape": df_goose_shape,
        "df_sv_summary": df_sv_summary,
        "df_goose_summary": df_goose_summary,
        "common_columns_types": common_columns_types
    }

    result_summary

    return


@app.cell
def _(df_train_full, mo, np, pd):
    mo.output.append(mo.ui.table(df_train_full.head()))
    # df_train_full.info() gibt nicht direkt an Marimo aus, daher manuell
    info_df = pd.DataFrame({
        'Non-Null Count': df_train_full.notnull().sum(),
        'Dtype': df_train_full.dtypes
    })
    mo.output.append(mo.ui.table(info_df))
    mo.output.append(mo.ui.table(df_train_full.describe(include=np.number)))
    mo.output.append(mo.ui.table(df_train_full.describe(include=['object', 'category'])))
    return


@app.cell
def _(df_train_full, np):
    numerical_cols = df_train_full.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df_train_full.select_dtypes(include=['object', 'category', 'string', 'bool']).columns.tolist()
    # Das Klassenlabel (typischerweise die letzte Spalte in ARFF, wenn nicht anders definiert)
    class_label_col = df_train_full.columns[-1]
    if class_label_col in numerical_cols: # Falls Klasse numerisch kodiert ist
        numerical_cols.remove(class_label_col)
    if class_label_col in categorical_cols:
        categorical_cols.remove(class_label_col)

    print(f"**Identifizierte numerische Spalten ({len(numerical_cols)}):** `{numerical_cols}`")
    print(f"**Identifizierte kategoriale Spalten ({len(categorical_cols)}):** `{categorical_cols}`")
    print(f"**Identifizierte Klassenspalte:** `{class_label_col}`")
    return


if __name__ == "__main__":
    app.run()
