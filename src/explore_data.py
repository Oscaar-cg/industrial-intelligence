import pandas as pd
import matplotlib.pyplot as plt

#load the dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

#display the first 5 rows
print("\nFIRST 5 ROWS")
print(df.head())

#display dataset dimensions
print("\nDATASETS SHAPE")
print(df.shape)

#display column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

#display dataset information
print("\nDATASET INFORMATION")
df.info()

#check missing values
print("\n MISSING VALUES")
print(df.isnull().sum())

#count machine failures
print("\nMACHINE FAILURE COUNTS")
print(df["Machine failure"].value_counts())

#count each failure type
failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\nFAILURE TYPE COUNTS")

for column in failure_columns:
    print(column, ":", df[column].sum())

#calculate failure percentage
failure_percentage = df["Machine failure"].mean() * 100

print("\nFAILURE PERCENTAGE")
print(round(failure_percentage, 2), "%")

#compare machines with and without failure

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

comparison = df.groupby("Machine failure")[features].mean()

print("\nAVERAGE MEASUREMENTS")
print(comparison.round(2))

#analize tool wear distribution by machine failure

tool_wear_stats = df.groupby("Machine failure")["Tool wear [min]"].describe()

print("\nTOOL WEAR DISTRIBUTION BY MACHINE FAILURE")
print(tool_wear_stats.round(2))

# visualize tool wear distribution by machine failure

tool_wear_no_failure = df[df["Machine failure"] == 0]["Tool wear [min]"]
tool_wear_failure = df[df["Machine failure"] == 1]["Tool wear [min]"]

plt.figure(figsize=(8, 5))

plt.boxplot(
    [tool_wear_no_failure, tool_wear_failure],
    tick_labels=["No failure (0)", "Failure (1)"]
)

plt.title("Tool wear distribution by machine failure")
plt.xlabel("Machine failure")
plt.ylabel("Tool wear (minutes)")

plt.ylim(0, 260)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

#compare average air temperature between failure groups

temperature_by_failure = df.groupby("Machine failure")["Air temperature [K]"].mean()

temperature_by_failure.plot(kind="bar")

plt.title("Average air temperature by machine failure")
plt.xlabel("Machine failure (0 = No, 1 = Yes)")
plt.ylabel("Average air temperature (K)")
plt.ylim(299, 302)

plt.show()

#compare average torque between failure groups

torque_by_failure = df.groupby("Machine failure")["Torque [Nm]"].mean()

torque_by_failure.plot(kind="bar")

plt.title("Average torque by machine failure")
plt.xlabel("Machine failure (0 = No, 1 = Yes)")
plt.ylabel("Average torque (Nm)")

plt.show()


#analyse correlations between operating variables and machine failure

correlation_columns = features + ["Machine failure"]
correlation_matrix = df[correlation_columns].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

#display correlation with machine failure

failure_correlations = (
    correlation_matrix["Machine failure"]
    .drop("Machine failure")
    .sort_values(ascending=False)
)

print("\nCORRELATIONS WITH MACHINE FAILURE")
print(failure_correlations.round(3))


#visualize the correlation matrix

plt.figure(figsize=(10, 8))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Pearson correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

#display correlation values inside each cell

for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            color="black"
        )

plt.title("Correlation Matrix - Industrial Machine Data")
plt.tight_layout()
plt.show()

#vIsualize the relationship between rational speed and torque

plt.figure(figsize=(8, 5))

plt.scatter(
    df["Rotational speed [rpm]"],
    df["Torque [Nm]"],
    alpha=0.4
)

plt.title("Rotational Speed vs Torque")
plt.xlabel("Rotational speed (rpm)")
plt.ylabel("Torque (Nm)")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()

#compare rotational speed and torque by machine failure

plt.figure(figsize=(8, 5))

#machine without failure
plt.scatter(
    df[df["Machine failure"] == 0]["Rotational speed [rpm]"],
    df[df["Machine failure"] == 0]["Torque [Nm]"],
    alpha=0.3,
    label="No failure",
    color="grey"
)

#machines with failure
plt.scatter(
    df[df["Machine failure"] == 1]["Rotational speed [rpm]"],
    df[df["Machine failure"] == 1]["Torque [Nm]"],
    alpha=0.8,
    label="Failure",
    color="red"
)

plt.title("Rotational Speed vs Torque by Machine Failure")
plt.xlabel("Rotational speed (rpm)")
plt.ylabel("Torque (Nm)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()