# Capstone Pipeline Script — Laura Smith

import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

### Step One: import and open datasets
data_folder = Path(__file__).resolve().parent

shelter = pd.read_excel(data_folder / "Intake_and_Outcome_Data_from_US_Animal_Shelters.xlsx")

income = pd.read_csv(data_folder / "CAINC1__ALL_AREAS_2019_2024.csv")


### Step Two: Clean the Data
shelter["Data Year"] = shelter["Data Year"].astype("string")

shelter.loc[
    (shelter["City"] == "Eureka") &
    (shelter["State"] == "Montana") &
    (shelter["Zip Code"] == "Unkno"),
    "Zip Code"
] = "59917"

shelter.loc[
    (shelter["City"] == "Williston") &
    (shelter["State"] == "North Dakota") &
    (shelter["Zip Code"] == "Unkno"),
    "Zip Code"
] = "58801"

shelter.loc[
    (shelter["City"] == "Wytheville") &
    (shelter["State"] == "Virginia") &
    (shelter["Zip Code"] == "Unkno"),
    "Zip Code"
] = "24382"

# Decision 27: Identify all columns whose names start with "Total: Non-Live Outcomes"
non_live_columns = [
    column for column in shelter.columns
    if column.startswith("Total: Non-Live Outcomes")
]

# Decision 35: Record shelter row count before cleaning
shelter_rows_before_cleaning = len(shelter)

# Decision 27: Remove any row with a negative value in any identified column
shelter = shelter.loc[
    ~(shelter[non_live_columns].lt(0).any(axis=1))
].copy()


# Decision 29: Remove the suffix " County" from shelter county names
shelter["County"] = shelter["County"].str.replace(
    " County", "", regex=False
)

# Decision 35: Record shelter row count after cleaning
shelter_rows_after_cleaning = len(shelter)


### Visualization 1
# Decision 35: Create a bar chart comparing shelter row counts before and after cleaning
plt.figure(figsize=(7, 5))
plt.bar(
    ["Before Cleaning", "After Cleaning"],
    [shelter_rows_before_cleaning, shelter_rows_after_cleaning]
)

# Decision 35: Add a title and axis labels
plt.title("Shelter Dataset: Before and After Cleaning")
plt.ylabel("Number of Rows")
plt.xlabel("Cleaning Stage")

# Decision 35: Display the row count above each bar
for x, count in enumerate([
    shelter_rows_before_cleaning,
    shelter_rows_after_cleaning
]):
    plt.text(x, count, f"{count:,}", ha="center", va="bottom")

# Decision 35: Save the cleaning validation chart in the visualizations folder
visualizations_folder = Path(__file__).resolve().parent.parent / "visualizations"
plt.tight_layout()
plt.savefig(
    visualizations_folder / "validation_1_before_and_after.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



# Decision 34: Remove the suffix " Parish" from shelter county names
shelter["County"] = shelter["County"].str.replace(
    " Parish", "", regex=False
)

# Decision 28: Delete the two unnecessary columns from income
income = income.drop(columns=["TableName", "IndustryClassification"])

# Decision 28: Remove quotation marks and preserve GeoFIPS as five-character text
income["GeoFIPS"] = (
    income["GeoFIPS"]
    .astype(str)
    .str.replace('"', "", regex=False)
    .str.zfill(5)
)


### Step 3: Data Extraction
# Decision 34: Extract county names from GeoName
income.insert(
    income.columns.get_loc("GeoName") + 1,
    "County",
    income["GeoName"].where(
        income["GeoName"].str.contains(",", na=False)
    ).str.split(",").str[0].str.strip()
)

# Decision 34: Remove the independent-city suffix, then append " city" only if needed
def normalize_independent_city(county):
    if isinstance(county, str) and " (Independent City)" in county:
        county = county.replace(" (Independent City)", "")
        if "City" not in county:
            county = county + " city"
    return county

income["County"] = income["County"].apply(normalize_independent_city)

# Decision 28: Convert state abbreviations into full state names for county records
state_names = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona",
    "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida",
    "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska",
    "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia"
}

# Decision 28: Populate State for county records and state-level GeoName records
# Decision 30: Extract state abbreviations and remove trailing asterisks for lookup
state_abbreviations = (
    income["GeoName"]
    .where(income["GeoName"].str.contains(",", na=False))
    .str.split(",").str[-1]
    .str.strip()
    .str.replace("*", "", regex=False)
    .str.strip()
)

# Decision 28: Convert county abbreviations and preserve full state names
income.insert(
    income.columns.get_loc("County") + 1,
    "State",
    income["GeoName"].map(state_names).fillna(
        state_abbreviations.map(state_names)
    )
)

## Virginia Irregular Handling
# Decision 34: Add " city" to specified Virginia independent-city names
virginia_independent_cities = [
    "Bristol",
    "Petersburg",
    "Danville",
    "Galax",
    "Hopewell",
    "Lynchburg",
    "Martinsville",
    "Salem",
    "Winchester"
]

# Decision 34: Expand the specified Virginia combined-area record into two independent cities
special_geo_name = "Dinwiddie, Colonial Heights + Petersburg, VA*"

special_rows = income.loc[
    income["GeoName"] == special_geo_name
].copy()

special_rows.loc[:, "County"] = [
    "Colonial Heights city"
] * len(special_rows)

special_rows.loc[:, "State"] = "Virginia"

petersburg_rows = income.loc[
    income["GeoName"] == special_geo_name
].copy()

petersburg_rows.loc[:, "County"] = "Petersburg city"
petersburg_rows.loc[:, "State"] = "Virginia"

# Decision 34: Add the two requested city records to the income dataset
income = pd.concat(
    [income, special_rows, petersburg_rows],
    ignore_index=True
)

# Decision 34: Create a Manassas city record from the specified combined-area record
manassas_rows = income.loc[
    income["GeoName"] == "Prince William, Manassas + Manassas Park, VA*"
].copy()

manassas_rows["County"] = "Manassas city"
manassas_rows["State"] = "Virginia"

# Decision 34: Add the requested Manassas city records to income
income = pd.concat(
    [income, manassas_rows],
    ignore_index=True
)

# Decision 34: Create a Franklin city record from the specified combined-area record
franklin_rows = income.loc[
    income["GeoName"] == "Southampton + Franklin, VA*"
].copy()

franklin_rows["County"] = "Franklin city"
franklin_rows["State"] = "Virginia"

# Decision 34: Add the requested Franklin city records to income
income = pd.concat(
    [income, franklin_rows],
    ignore_index=True
)

# Decision 35: Identify income records with combined county names
combined_counties = income["County"].str.contains(
    " + ", regex=False, na=False
)

# Decision 35: Identify counties already listed independently in each state
existing_counties = set(
    zip(
        income.loc[~combined_counties, "County"],
        income.loc[~combined_counties, "State"]
    )
)

# Decision 35: Expand combined county records only for counties not already listed
combined_rows = income.loc[combined_counties].copy()
combined_rows["County"] = combined_rows["County"].str.split(
    " + ", regex=False
)
combined_rows = combined_rows.explode("County")
combined_rows["County"] = combined_rows["County"].str.strip()

# Decision 35: Exclude expanded records when that county already exists independently
combined_rows = combined_rows.loc[
    ~combined_rows.apply(
        lambda row: (row["County"], row["State"]) in existing_counties,
        axis=1
    )
]

# Decision 35: Keep original independent records and add only needed county records
income = pd.concat(
    [income.loc[~combined_counties], combined_rows],
    ignore_index=True
)


# Decision 34: Correct the capitalization of LaGrange, Indiana
income.loc[
    (income["State"] == "Indiana") &
    (income["County"] == "Lagrange"),
    "County"
] = "LaGrange"

# Decision 34: Correct the characters of Doña Ana, New Mexico
income.loc[
    (income["State"] == "New Mexico") &
    (income["County"] == "DoÒa Ana"),
    "County"
] = "Doña Ana"

income.loc[
    (income["State"] == "Virginia") &
    (income["County"].isin(virginia_independent_cities)),
    "County"
] = income["County"] + " city"


# Decision 34: Remove extra whitespace from the resulting county names
income["County"] = income["County"].str.strip()


### Step 4: Integration
# Decision 31: Identify the six income year columns
year_columns = ["2019", "2020", "2021", "2022", "2023", "2024"]

# Decision 31: Replace the exact text "(NA)" with true pandas null values
income[year_columns] = income[year_columns].replace("(NA)", pd.NA)

# Decision 31: Convert all six year columns to numeric values
income[year_columns] = income[year_columns].apply(pd.to_numeric, errors="raise")


## Verification 1
# Decision 32: Warn if income year columns are not numeric
for column in year_columns:
    if not pd.api.types.is_numeric_dtype(income[column]):
        print(f"\nWARNING - Income column {column} is not numeric.")
        print("Data type:", income[column].dtype)

# Decision 30: Reshape income year columns into rows and retain only the two required measures
income_long = income.melt(
    id_vars=["GeoName", "County", "State", "LineCode"],
    value_vars=["2019", "2020", "2021", "2022", "2023", "2024"],
    var_name="Year",
    value_name="Income Value"
)

# Decision 32: Store Year as text for consistent merging
income_long["Year"] = income_long["Year"].astype("string")

# Decision 32: Warn if Year is not stored as text
if not pd.api.types.is_string_dtype(income_long["Year"].dtype):
    print("\nWARNING - Income Year is not stored as text.")

income_long["LineCode"] = pd.to_numeric(
    income_long["LineCode"], errors="coerce"
)

# Decision 30: Keep only county-level records for Population and Per Capita Personal Income
income_long = income_long.loc[
    income_long["LineCode"].isin([2, 3]) &
    income_long["GeoName"].str.contains(",", na=False)
].copy()

# Decision 30: Separate the population and per capita income measures
population = income_long.loc[
    income_long["LineCode"] == 2,
    ["County", "State", "Year", "Income Value"]
].rename(columns={"Income Value": "Population"})

per_capita_income = income_long.loc[
    income_long["LineCode"] == 3,
    ["County", "State", "Year", "Income Value"]
].rename(columns={"Income Value": "Per Capita Personal Income"})

# Decision 30: Combine the two measures by county, state, and year
income_wide = population.merge(
    per_capita_income,
    on=["County", "State", "Year"],
    how="outer",
    validate="one_to_one"
)

# Decision 30: Record the original shelter row count before merging
original_row_count = len(shelter)

# Decision 30: Merge income measures into shelter while retaining all shelter rows
shelter_income = shelter.merge(
    income_wide,
    left_on=["County", "State", "Data Year"],
    right_on=["County", "State", "Year"],
    how="left",
    validate="many_to_one",
    indicator = True
)


### Step 5: Verification Checks
## Verification 2
# Decision 32: Warn if shelter rows were lost or multiplied
if len(shelter_income) != original_row_count:
    print("\nWARNING - Shelter row count changed during merge.")
    print(f"Before merge: {original_row_count}")
    print(f"After merge: {len(shelter_income)}")
else:
    print("PASS - Shelter row count was preserved.")


## Verification 3
# Decision 32: Report unmatched shelter county/state/year combinations
unmatched = shelter_income.loc[shelter_income["_merge"] == "left_only"]

if not unmatched.empty:
    print("\nWARNING - Shelter records have no matching income record:")
    print(f"Unmatched rows: {len(unmatched)}")
    print(
        unmatched[["County", "State", "Data Year"]]
        .drop_duplicates()
        .to_string(index=False)
    )
else:
    print("PASS - All shelter records matched income data.")


## Verification 4
# Decision 36: Identify shelter rows where Population or Per Capita Personal Income is missing
missing_income_data = shelter_income.loc[
    shelter_income["Population"].isna() |
    shelter_income["Per Capita Personal Income"].isna()
].copy()

# Decision 36: Print all shelter rows with missing population or income values
if not missing_income_data.empty:
    print("\nWARNING - Shelter records have missing population or income values:")
    print(f"Rows with missing values: {len(missing_income_data)}")

    # Decision 36: Show which income measure is missing for each affected row
    missing_income_data["Missing Population"] = (
        missing_income_data["Population"].isna()
    )
    missing_income_data["Missing Per Capita Personal Income"] = (
        missing_income_data["Per Capita Personal Income"].isna()
    )

    # Decision 36: List the affected shelter records and their income values
    print(
        missing_income_data[
            [
                "Organization Name",
                "City",
                "County",
                "State",
                "Data Year",
                "Population",
                "Per Capita Personal Income",
                "Missing Population",
                "Missing Per Capita Personal Income"
            ]
        ].to_string(index=False)
    )
else:
    print("PASS - All shelter records have population and income values.")


### Visualization 2
# Decision 37: Define the three datasets to compare
datasets = {
    "Original Shelter": shelter,
    "Original Income": income,
    "Combined": shelter_income
}

# Decision 37: Count columns by broad data-type category in each dataset
type_counts = {}

for dataset_name, df in datasets.items():
    type_counts[dataset_name] = {
        "Text": sum(
            pd.api.types.is_string_dtype(df[col].dtype)
            or pd.api.types.is_object_dtype(df[col].dtype)
            for col in df.columns
        ),
        "Integer": sum(
            pd.api.types.is_integer_dtype(df[col].dtype)
            and not pd.api.types.is_bool_dtype(df[col].dtype)
            for col in df.columns
        ),
        "Float": sum(
            pd.api.types.is_float_dtype(df[col].dtype)
            for col in df.columns
        ),
        "Boolean": sum(
            pd.api.types.is_bool_dtype(df[col].dtype)
            for col in df.columns
        )
    }

# Decision 37: Convert the data-type counts into a DataFrame
type_counts_df = pd.DataFrame(type_counts)

# Decision 37: Create a grouped bar chart with datasets as groups and types as colors
ax = type_counts_df.T.plot(kind="bar", figsize=(10, 6))

# Decision 37: Label the chart
ax.set_title("Column Data Types Across the Three Datasets")
ax.set_xlabel("Dataset")
ax.set_ylabel("Number of Columns")
ax.legend(title="Variable Type")
ax.set_xticklabels(type_counts_df.columns, rotation=0)

# Decision 37: Add count labels above each bar
for container in ax.containers:
    ax.bar_label(container, fmt="%d", padding=2)

# Decision 37: Save the chart in the existing visualizations folder
visualizations_folder = Path(__file__).resolve().parent.parent / "visualizations"
plt.tight_layout()
plt.savefig(
    visualizations_folder / "validation_2_before_and_after.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



### Visualization 3
# Decision 39: Import matplotlib for the validation visualizations
import matplotlib.pyplot as plt

# Decision 39: Preserve original shelter county, state, and year values
shelter_keys_before = shelter[["County", "State", "Data Year"]].copy()

# Decision 39: Extract the year from the original income GeoName/year records
# GeoName remains combined, such as "County, State"
income_year_columns = ["2019", "2020", "2021", "2022", "2023", "2024"]

income_original_long = income.melt(
    id_vars=["GeoName"],
    value_vars=income_year_columns,
    var_name="Year",
    value_name="Income Value"
)

# Decision 39: Keep only records with a county/state-style GeoName
income_original_long = income_original_long.loc[
    income_original_long["GeoName"].str.contains(",", na=False)
].copy()

# Decision 39: Count shelter county/state/year combinations without an exact
# matching original combined GeoName/year combination
shelter_keys_before["Data Year"] = (
    shelter_keys_before["Data Year"].astype("string")
)

income_original_keys = set(
    zip(
        income_original_long["GeoName"],
        income_original_long["Year"].astype("string")
    )
)

shelter_original_keys = set(
    zip(
        shelter_keys_before["County"].astype("string") + ", " +
        shelter_keys_before["State"].astype("string"),
        shelter_keys_before["Data Year"]
    )
)

unmatched_before = len(shelter_original_keys - income_original_keys)

# Decision 39: Plot the number of unmatched shelter combinations before cleaning
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(
    ["Unmatched county/state/year"],
    [unmatched_before]
)
ax.set_title("Shelter Records Without an Exact Original Income Match")
ax.set_ylabel("Number of Unique Combinations")
ax.bar_label(ax.containers[0], fmt="%d", padding=3)
plt.tight_layout()
plt.savefig(
    visualizations_folder / "validation_3_before.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Decision 39: Count shelter records with no matching income record after merging
# Run this section after shelter_income is created and before _merge is dropped
no_income_match = int(
    (shelter_income["_merge"] == "left_only").sum()
)

# Decision 39: Plot the number of shelter records without a matching income row
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(
    ["No matching income record"],
    [no_income_match]
)
ax.set_title("Shelter Records Without a Matching Income Record After Cleaning")
ax.set_ylabel("Number of Shelter Records")
ax.bar_label(ax.containers[0], fmt="%d", padding=3)
plt.tight_layout()
plt.savefig(
    visualizations_folder / "validation_3_after.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


### Step 6: Close and save the file
# Decision 32: Remove the temporary merge indicator
shelter_income = shelter_income.drop(columns=["_merge"])

# Decision 30: Remove the redundant Year column from the merged result
shelter_income = shelter_income.drop(columns=["Year"])

# Decision 30: Place the two new columns immediately after Data Year
columns = shelter_income.columns.tolist()
columns.remove("Population")
columns.remove("Per Capita Personal Income")
year_position = columns.index("Data Year") + 1
columns[year_position:year_position] = [
    "Population",
    "Per Capita Personal Income"
]
shelter_income = shelter_income[columns]

# Decision 30: Verify that the merge did not change the shelter row count
assert len(shelter_income) == original_row_count, (
    "The merged dataset has a different row count than the original shelter dataset."
)

## Verification 5
# Decision 32: Warn if merged income measures are not numeric
for column in ["Population", "Per Capita Personal Income"]:
    if not pd.api.types.is_numeric_dtype(shelter_income[column]):
        print(f"\nWARNING - {column} is not numeric.")
        print("Data type:", shelter_income[column].dtype)

# Decision 30: Export the merged dataset to a new Excel file
output_file = Path(__file__).resolve().parent.parent / "shelter_income_data.xlsx"
shelter_income.to_excel(output_file, index=False)