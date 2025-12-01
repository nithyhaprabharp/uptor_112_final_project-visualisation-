"""Visualization - matplotlib & seaborn"""

print("Assignment-2 : visualization - matplotlib and seaborn")

"""importing libraries"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px

# """Loading dataset"""

df = pd.read_csv("titanic.csv")


# """Titanic dataset analysis"""

# print(df)
#
# df= df.head()
# print(df)
#
# data_shape=df.shape
# print(data_shape)

# data_info= df.info()
# print(data_info)

# data_column= df.columns
# print(data_column)

"""data cleaning,processing & handling"""

# """Dropping of columns ticket ,cabin"""

df.drop(columns=["Ticket","Cabin"],inplace=True)

# data_column= df.columns
# print(data_column)

# """finding columns with null values"""

# data_null_columns= df.isna().sum()
# print(data_null_columns)

"""filling the null values of age and embarked with most occuring values"""
"""filling the blank age column to most frequent value and changing to integer value"""

df["Age"]=df["Age"].fillna(df["Age"].mode()[0]).astype("int")
df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])

"""checking on the null values are updated after filling and no null in any column"""

# data_nullcolumn= df.isna().sum()
# print(data_nullcolumn)

"""check for duplicate rows if any"""

data_duplicate= df.duplicated().sum()
print(data_duplicate)

"""check on the count of age and embark"""

data_age= df["Age"].value_counts()
data_embarked= df["Embarked"].value_counts()

print(data_age)
print(data_embarked)

"""EDA(Exploratory data Analysis & Visualization"""

"""barchart with matplotlib - gender"""

print(" Barchart with matplotlib ")


"""Count Gender outcomes"""
Gender_counts = df['Sex'].value_counts()

# Renaming label index for clarity
Gender_counts.index = ['Male', 'Female']

# Plot bar chart

plt.figure(figsize=(8,5))
plt.bar(Gender_counts.index, Gender_counts.values, color=['blue', 'pink'], edgecolor='black')
plt.title("Titanic Passenger Gender Analysis")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.show()


""" Barchart with matplotlib and seaborn paramters"""

print(" Barchart with both matplotlib and seaborn paramters ")


print("display of 3 charts - i.e 3 subplot")

plt.figure(figsize=(16,6))

plt.subplot(1,3,1)   # First chart (left)
sns.countplot(x='Survived', hue='Survived',data=df, palette="Set1")
plt.title("Survival Count")

plt.subplot(1,3,2)   # Third chart (right)
sns.countplot(x='Sex',hue='Survived', data=df, palette="Set3")
plt.title("Gender Survival Count")

plt.subplot(1,3,3)   # Second chart (middle)
sns.countplot(x='Pclass',hue='Survived', data=df, palette="Set2")
plt.title("Survival-Passenger Class ")


# """ Common title for all charts /subplots"""
plt.suptitle("Titanic Survival Overview - Subplot with 3 Charts", fontsize=16, fontweight='bold')


plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit suptitle
plt.show()


print("------------------------------------------")



# """Histogram of Age distribution with gender seperatly"""

print("Histoplot of Age distribution with gender seperatly")

fig, axes = plt.subplots(1, 2, figsize=(17,6))

sns.histplot(df[df['Sex']=='male']['Age'], kde=True, bins=30, color="blue", ax=axes[0])
axes[0].set_title("Age Distribution - Male")

sns.histplot(df[df['Sex']=='female']['Age'], kde=True, bins=30, color="pink", ax=axes[1])
axes[1].set_title("Age Distribution - Female")

plt.suptitle("Titanic Age Distribution by Gender", fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.95])
plt.show()

print("------------------------------------------")


"""BOX PLOT with Matplotlib and seaborn """

print(" BOX PLOT with both matplotlib and seaborn paramters ")


plt.figure(figsize=(10,6))
sns.boxplot(x='Pclass', y='Fare', hue='Sex', data=df, palette="Set2")
plt.title("Titanic Pclass Fare Distribution by Class and Gender")
plt.show()



print("------------------------------------------")




"""PIE CHART with Matplotlib and seaborn """

print(" PIE CHART with both matplotlib and seaborn paramters ")

# """Count survival values"""

survival_counts = df['Survived'].value_counts()

plt.figure(figsize=(6,6))
plt.pie(
    survival_counts,
    labels=['Did Not Survive', 'Survived'],
    autopct='%1.1f%%',
    colors=['red','green'],
    startangle=90
)
plt.title("Titanic Survival Distribution")
plt.show()


print("------------------------------------------")




"""CORRELATION MATRIX PLOT with Matplotlib and seaborn """

print(" CORRELATION MATRIX -HEAT MAP with both matplotlib and seaborn paramters ")

# Drop PassengerId before correlation
corr = df.drop(columns=['PassengerId']).corr(numeric_only=True)

# Plot heatmap

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix (without PassengerId)")
plt.show()


print("------------------------------------------")


"""SCATTER PLOT with Matplotlib and seaborn """

print(" SCATTER PLOT with both matplotlib and seaborn paramters ")

fig = px.scatter(
    df,
    x='Age',
    y='Pclass',
    color='Survived',
    hover_data=['Name', 'Sex','Age','Survived','Pclass'],
    title='Pclass vs Age with Survival Info'
)
fig.show()



print("------------------------------------------")



"""PAIR PLOT with Matplotlib and seaborn """

print(" PAIR PLOT with both matplotlib and seaborn paramters ")

## Rename columns for clarity
df_renamed = df.rename(columns={
    'Age': 'Age',
    'Fare': 'Fare',
    'SibSp': 'SibSP',
    'Parch': 'ParCH',
    'Pclass': 'PClass'
})

# Set context and style for readability
sns.set_context("notebook", font_scale=1)
sns.set_style("whitegrid")

# Create pairplot with larger boxes
pair_plot = sns.pairplot(
    df_renamed[['Age', 'Fare', 'PClass',
                'SibSP', 'ParCH', 'Survived']],
    hue='Survived',
    diag_kind='kde',
    height=1.5  # increase size of each subplot
)

# Adjust layout so labels don’t get cut off
plt.tight_layout()
plt.show()


print("------------------------------------------")


