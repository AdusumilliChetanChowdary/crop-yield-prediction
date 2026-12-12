import pandas as pd


fert_df = pd.read_csv('fert.csv')
cpdata_df = pd.read_csv('cpdata.csv')


fert_crops = fert_df['Crop Type'].unique()
cpdata_crops = cpdata_df['label'].unique()


unique_fert_crops = set(fert_crops)
unique_cpdata_crops = set(cpdata_crops)


all_unique_crops = unique_fert_crops.union(unique_cpdata_crops)


fert_unique_sorted = sorted(unique_fert_crops)
cpdata_unique_sorted = sorted(unique_cpdata_crops)


crops_df = pd.DataFrame({
    'Crops in fert.csv': pd.Series(fert_unique_sorted),
    'Crops in cpdata.csv': pd.Series(cpdata_unique_sorted)
})


print("\nSide-by-Side Comparison of Crops in fert.csv and cpdata.csv:")
print(crops_df)


print("\nCrops in fert.csv (Unique):")
print(sorted(fert_unique_sorted))

print("\nCrops in cpdata.csv (Unique):")
print(sorted(cpdata_unique_sorted))


print("\nAll unique crops from both files (no duplicates):")
print(sorted(all_unique_crops))
