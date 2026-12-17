# Day 02: Data Preprocessing

A simple guide explaining every function and concept used in the Day 02 data preprocessing workflow (`data_preprocessing_tools.ipynb` with `Data.csv`).

---

## Core Concepts

### What is a DataFrame?

A **DataFrame** (from the `pandas` library) is a two-dimensional, table-like data structure with labeled rows and columns—similar to an Excel spreadsheet or a SQL table. Each column can hold a different data type (text, integers, decimals, etc.), making it easy to inspect, clean, and manipulate tabular datasets.

### What is `iloc`?

**`iloc`** (integer-location based indexing) is a pandas DataFrame property used to select specific rows and columns by their numerical index positions (starting from `0`).

Its general syntax follows `[rows, columns]`:

- `:` selects all rows or all columns.
- `:-1` selects everything up to (but excluding) the last column.
- `-1` selects only the last column.
- Appending `.values` converts the selected DataFrame slice into a NumPy array for machine learning libraries.

### What is `SimpleImputer`?

**`SimpleImputer`** (from `sklearn.impute` in **scikit-learn**) is a preprocessing tool used to handle missing values in a dataset. Instead of deleting rows that have empty cells, it fills those missing entries with a calculated replacement value (such as the mean, median, most frequent value, or a constant).
**`SimpleImputer`** (from `sklearn.impute` in **scikit-learn**) is a preprocessing tool used to handle missing values in a dataset. Instead of deleting rows that have empty cells, it fills those missing entries with a calculated replacement value or constant.

#### `missing_values` options (what counts as missing)

The `missing_values` parameter tells `SimpleImputer` which placeholder in the dataset should be treated as missing (default is `np.nan`):

- **`np.nan`**: Standard floating-point "Not a Number" value (default for numeric data).
- **`None`**: Python's null object, often present in object or text columns.
- **`pd.NA`**: Pandas' nullable missing-value indicator.
- **Custom numeric placeholder** (e.g., `-1`, `0`, `-999`): Useful when a dataset encodes unknown values with a special sentinel number.
- **Custom string placeholder** (e.g., `'?'`, `'NA'`, `'N/A'`, `''`): Useful when a dataset marks missing entries with text.

#### `strategy` options (how missing values are replaced)

The `strategy` parameter determines what value replaces each missing entry (default is `'mean'`):

- **`'mean'`**: Replaces missing values with the **average (mean)** of each column. Works only with numeric data.
- **`'median'`**: Replaces missing values with the **middle value (median)** of each column. Works only with numeric data and is less sensitive to outliers than `'mean'`.
- **`'most_frequent'`**: Replaces missing values with the **most common value (mode)** of each column. Works with both numeric and string/categorical data (if there is a tie, the smallest value is used).
- **`'constant'`**: Replaces missing values with a fixed value specified by the `fill_value` parameter. Works with both numeric and string/categorical data (if `fill_value` is `None`, it defaults to `0` for numeric data and `'missing_value'` for strings/objects).
- **Custom callable** *(scikit-learn 1.5+)*: Accepts a custom function that takes a column's non-missing values (1D array) and returns a single replacement scalar.

---

## Function-by-Function Breakdown

### 1. Importing Libraries

- **`numpy` (`np`)**: Provides fast multi-dimensional array operations, mathematical functions, and `np.nan` to represent missing numerical values.
- **`matplotlib.pyplot` (`plt`)**: A plotting library used to create charts and visualize data.
- **`pandas` (`pd`)**: Used to load, structure, and manipulate tabular data using DataFrames.

### 2. Importing the Dataset

- **`pd.read_csv()`**: Reads a CSV file (`Data.csv`) and loads its contents into a pandas DataFrame.
- **`dataset.iloc[:, :-1].values`**: Extracts the **independent variables / features (`X`)** by selecting all rows and all columns except the last one, then converting them to a NumPy array.
- **`dataset.iloc[:, -1].values`**: Extracts the **dependent variable / target (`y`)** by selecting all rows and only the final column, then converting it to a NumPy array.

### 3. Taking Care of Missing Data

- **`SimpleImputer(missing_values=np.nan, strategy='mean')`**: Initializes the imputer to find missing `NaN` values and replace them with the average (mean) of each column.
- **`imputer.fit()`**: Examines the selected numeric columns (`Age` and `Salary`, indices `1` and `2`, since slice `1:3` excludes `3`) and computes their column means.
- **`imputer.transform()`**: Replaces the missing cells in those same columns with the means calculated during `fit()`.

### 4. Encoding Categorical Data

Machine learning models require numbers rather than text labels, so categorical columns must be converted into numeric form.

#### Encoding the Independent Variable (`Country`)

- **`OneHotEncoder()`**: Converts each unique category (e.g., `France`, `Spain`, `Germany`) into separate binary columns (`0`s and `1`s) so the model does not assume any numerical ranking between categories.
- **`ColumnTransformer()`**: Applies `OneHotEncoder()` specifically to column index `0` while `remainder='passthrough'` keeps the remaining columns (`Age`, `Salary`) unchanged.
- **`ct.fit_transform()`**: Learns the unique categories and applies the transformation in a single step.
- **`np.array()`**: Ensures the transformed feature matrix is stored as a standard NumPy array.

#### Encoding the Dependent Variable (`Purchased`)

- **`LabelEncoder()`**: Converts categorical target labels (`No`, `Yes`) into numeric integers (`0`, `1`).
- **`le.fit_transform()`**: Learns the unique target classes and transforms them into numbers in one step.

### 5. Splitting the Dataset into Training and Test Sets

- **`train_test_split()`** (from `sklearn.model_selection`): Divides `X` and `y` into four subsets (`X_train`, `X_test`, `y_train`, `y_test`) so a model can learn on the training data and be evaluated on unseen test data.
  - **`test_size=0.2`**: Reserves 20% of the data for testing and uses 80% for training.
  - **`random_state=1`**: Fixes the random seed so the split produces the exact same result every time the code runs.

### 6. Feature Scaling

- **`StandardScaler()`** (from `sklearn.preprocessing`): Standardizes numerical features so they share a common scale (mean of `0` and standard deviation of `1`). This prevents large-value features like `Salary` from dominating smaller-value features like `Age`.
- **`sc.fit_transform()`**: Computes the mean and standard deviation from the numeric columns of the training set (`X_train[:, 3:]`, skipping the already binary one-hot encoded columns) and scales them.
- **`sc.transform()`**: Scales the numeric columns of the test set (`X_test[:, 3:]`) using the **same** mean and standard deviation learned from the training set, preventing data leakage from the test set into training.
