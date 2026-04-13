# Simple Uber EDA (works online if pandas + matplotlib + seaborn exist)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data (make sure 'uber-raw-data-sep14.csv' is uploaded/available)
df = pd.read_csv('uber-raw-data-sep14.csv')

# Convert to datetime and create hour/weekday
df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
df['hour'] = df['pickup_datetime'].dt.hour
df['weekday'] = df['pickup_datetime'].dt.weekday
df['date'] = df['pickup_datetime'].dt.date

# Filter to NYC-like bounds
df = df[(df['pick_longitude'] > -74.05) & (df['pick_longitude'] < -73.75)]
df = df[(df['pick_latitude'] > 40.63) & (df['pick_latitude'] < 40.85)]

# Hourly trips bar
hour_trips = df.groupby('hour').size()
plt.figure(figsize=(12, 6))
hour_trips.plot(kind='bar', color='skyblue', alpha=0.8)
plt.title('Trips by Hour of Day (Peak: 5-8 PM)')
plt.xlabel('Hour')
plt.ylabel('Number of Trips')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Weekday trips bar
weekday_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
weekday_trips = df.groupby('weekday').size()
plt.figure(figsize=(10, 6))
plt.bar(weekday_labels, weekday_trips.values, color='lightcoral', alpha=0.8)
plt.title('Trips by Weekday (Peak: Tue-Fri)')
plt.ylabel('Number of Trips')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Weekday vs hour heatmap
weekday_hour = df.groupby(['weekday', 'hour']).size().unstack(fill_value=0)
plt.figure(figsize=(12, 8))
sns.heatmap(weekday_hour, cmap='YlOrRd', annot=False)
plt.title('Heatmap of Trips (Weekday vs Hour)')
plt.xlabel('Hour')
plt.ylabel('Weekday (0=Mon, 6=Sun)')
plt.tight_layout()
plt.show()

# Pickup scatter map
plt.figure(figsize=(12, 10))
plt.scatter(df['pick_longitude'], df['pick_latitude'], alpha=0.3, s=1, c='blue')
plt.title('NYC Uber Pickup Hotspots (Manhattan, JFK, LaGuardia)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Hexbin density map
plt.figure(figsize=(12, 10))
plt.hexbin(df['pick_longitude'], df['pick_latitude'], gridsize=100, cmap='YlOrRd', mincnt=1)
plt.colorbar(label='Trip Count')
plt.title('Uber Pickup Density Heatmap (NYC)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.tight_layout()
plt.show()

# Summary stats
top_hours = hour_trips.sort_values(ascending=False).head(5)
print("🔝 TOP 5 BUSIEST HOURS:")
for h, c in top_hours.items():
    print(f"{h}:00 - {c:,} trips")

top_weekdays = df.groupby('weekday').size().sort_values(ascending=False).head(3)
print("\n📅 TOP BUSIEST WEEKDAYS:")
for d, c in top_weekdays.items():
    print(f"{weekday_labels[d]} - {c:,} trips")

# Export summary
summary = df.groupby(['hour', 'weekday']).size().reset_index(name='trip_count')
summary.to_csv('uber_analysis_summary.csv', index=False)

print("\n✅ Summary saved as 'uber_analysis_summary.csv'")
