import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import calendar
from io import StringIO

st.set_page_config(page_title="Uber Ride Analytics (2024)", layout="wide")

@st.cache_data
def load_and_clean(path="ncr_ride_bookings.csv"):
    df = pd.read_csv(path, dtype=str)

    df.columns = df.columns.str.strip()

    str_cols = df.select_dtypes(include='object').columns.tolist()
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].str.replace('"', '', regex=False).replace(
            {'null': pd.NA, 'None': pd.NA, 'nan': pd.NA}
        )

    df = df.where(pd.notna(df), None)

    if 'Date' in df.columns and 'Time' in df.columns:
        df['datetime'] = pd.to_datetime(
            df['Date'].fillna('') + ' ' + df['Time'].fillna(''),
            errors='coerce'
        )
    elif 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

    # Numeric conversions
    numeric_cols = ['Avg VTAT','Avg CTAT','Booking Value',
                    'Ride Distance','Driver Ratings','Customer Rating']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Standardize Booking Status
    if 'Booking Status' in df.columns:
        df['Booking Status'] = df['Booking Status'].fillna('').str.strip()
        df['Booking Status_standard'] = df['Booking Status'].apply(
            lambda x: (
                'Cancelled - No Driver' if 'No Driver' in x else
                ('Incomplete Ride' if 'Incomplete' in x else
                ('Completed' if 'Completed' in x else x))
            )
        )
    else:
        df['Booking Status_standard'] = None

    # Cancel counts
    df['Cancelled Rides by Driver_num'] = pd.to_numeric(
        df.get('Cancelled Rides by Driver', pd.Series([None]*len(df))),
        errors='coerce'
    )
    df['Cancelled Rides by Customer_num'] = pd.to_numeric(
        df.get('Cancelled Rides by Customer', pd.Series([None]*len(df))),
        errors='coerce'
    )

    # Cancellation type function
    def compute_cancel_type(row):
        status = str(row.get('Booking Status') or "").strip()
        r1 = str(row.get('Reason for cancelling by Customer') or "").strip()
        r2 = str(row.get('Driver Cancellation Reason') or "").strip()

        if row.get('Cancelled Rides by Driver_num') and row['Cancelled Rides by Driver_num'] > 0:
            return 'Cancelled by driver'
        if "No Driver" in status:
            return 'Cancelled - No driver'
        if row.get('Cancelled Rides by Customer_num') and row['Cancelled Rides by Customer_num'] > 0:
            return 'Cancelled by customer'
        if "Incomplete" in status:
            return "Incomplete Ride"
        if "Completed" in status:
            return "Completed"
        return "Other"

    df['cancel_type'] = df.apply(compute_cancel_type, axis=1)

    df['ride_completed'] = df['Booking Status_standard'].apply(
        lambda x: 1 if x == 'Completed' else 0
    )
    df['ride_cancelled'] = df['Booking Status_standard'].apply(
        lambda x: 1 if 'Cancelled' in str(x) else 0
    )

    df['Booking Value'] = pd.to_numeric(df.get('Booking Value', pd.Series([np.nan]*len(df))), errors='coerce')
    df['effective_revenue'] = df.apply(
        lambda r: r['Booking Value'] if r['ride_completed']==1 else 0,
        axis=1
    )

    df['year'] = df['datetime'].dt.year
    df['month'] = df['datetime'].dt.month
    df['month_name'] = df['datetime'].dt.month.apply(
        lambda x: calendar.month_abbr[x] if not pd.isna(x) and x>0 else None
    )
    df['day_of_week'] = df['datetime'].dt.day_name()
    df['hour'] = df['datetime'].dt.hour

    # Distance bucket
    def distance_category(x):
        try:
            if np.isnan(x): return 'Unknown'
            if x < 5: return 'Short'
            if x < 20: return 'Medium'
            return 'Long'
        except:
            return 'Unknown'
    df['distance_category'] = df['Ride Distance'].apply(distance_category)

    # Peak/off-peak
    df['ride_period'] = df['hour'].apply(
        lambda h: 'Peak' if (h>=7 and h<=10) or (h>=17 and h<=21) else 'Off-Peak'
    )

    # Final string cleanup
    for c in ['Vehicle Type','Payment Method','Pickup Location','Drop Location','Customer ID','Booking ID']:
        if c in df.columns:
            df[c] = df[c].astype(str).replace({'nan': None})

    return df


# Load data
df = load_and_clean("ncr_ride_bookings.csv")

# Sidebar filters
st.sidebar.header("Filters")
min_date = df['datetime'].min()
max_date = df['datetime'].max()
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date.date() if pd.notna(min_date) else pd.to_datetime("01-01-2024").date(),
           max_date.date() if pd.notna(max_date) else pd.to_datetime("31-12-2024").date()),
    help="Select a date range"
)

if isinstance(date_range, (pd.Timestamp, )):
    date_range = (date_range, date_range)
elif isinstance(date_range, list) and len(date_range) == 1:
    date_range = (date_range[0], date_range[0])


vehicle_options = sorted(df['Vehicle Type'].dropna().unique().tolist()) if 'Vehicle Type' in df.columns else []
selected_vehicles = st.sidebar.multiselect("Vehicle Type", options=vehicle_options, default=vehicle_options[:5])

payment_options = sorted(df['Payment Method'].dropna().unique().tolist()) if 'Payment Method' in df.columns else []
selected_payments = st.sidebar.multiselect("Payment Method", options=payment_options, default=payment_options)

period_options = ['Peak','Off-Peak']
selected_periods = st.sidebar.multiselect("Ride Period", options=period_options, default=period_options)

# Apply filters
start_dt = pd.to_datetime(str(date_range[0]))
end_dt = pd.to_datetime(str(date_range[1])) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
mask = (df['datetime'] >= start_dt) & (df['datetime'] <= end_dt)
if selected_vehicles:
    mask &= df['Vehicle Type'].isin(selected_vehicles)
if selected_payments:
    mask &= df['Payment Method'].isin(selected_payments)
if selected_periods:
    mask &= df['ride_period'].isin(selected_periods)

df_f = df[mask].copy()

# KPIs
total_rides = len(df_f)
completed = int(df_f['ride_completed'].sum())
cancelled = int(df_f['ride_cancelled'].sum())
total_revenue = float(df_f['effective_revenue'].sum())
avg_rating = float(df_f['Customer Rating'].mean(skipna=True)) if 'Customer Rating' in df_f.columns else np.nan
cancellation_rate = (cancelled/total_rides*100) if total_rides>0 else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Rides", f"{total_rides:,}")
k2.metric("Completed Rides", f"{completed:,}")
k3.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")
k4.metric("Total Revenue", f"₹{total_revenue:,.0f}")

st.markdown("### Business overview")
c1, c2 = st.columns([2,1])
with c1:
    # Monthly trend
    monthly = df_f.dropna(subset=['month']).groupby('month').agg(rides=('Booking ID','count')).reset_index().sort_values('month')
    # map months to names and keep order
    monthly['month_name'] = monthly['month'].apply(lambda x: calendar.month_abbr[int(x)])
    fig_month = px.line(monthly, x='month_name', y='rides', markers=True, title="Monthly Booking Trends")
    st.plotly_chart(fig_month, use_container_width=True)

    # Revenue by vehicle
    rev_vehicle = df_f.groupby('Vehicle Type').agg(revenue=('effective_revenue','sum')).reset_index().sort_values('revenue', ascending=False)
    fig_rev = px.bar(rev_vehicle, x='Vehicle Type', y='revenue', title="Revenue by Vehicle Type", text='revenue')
    fig_rev.update_layout(xaxis={'categoryorder':'total descending'})
    st.plotly_chart(fig_rev, use_container_width=True)

with c2:
    # Cancellation breakdown
    cancel_summary = df_f['cancel_type'].value_counts(dropna=True).reset_index()
    cancel_summary.columns = ['type','count']
    if not cancel_summary.empty:
        fig_cancel = px.pie(cancel_summary, names='type', values='count', title="Cancellation Breakdown")
        st.plotly_chart(fig_cancel, use_container_width=True)
    else:
        st.write("No cancellations in filtered data")

# Additional charts row
st.markdown("---")
r1, r2 = st.columns(2)
with r1:
    # Revenue distribution by distance category
    fig_box = px.box(df_f, x='distance_category', y='effective_revenue', title="Revenue Distribution by Trip Distance")
    st.plotly_chart(fig_box, use_container_width=True)

with r2:
    # Ratings distribution
    if 'Customer Rating' in df_f.columns:
        fig_hist = px.histogram(df_f, x='Customer Rating', nbins=10, title="Customer Ratings Distribution")
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.write("No rating data available")

# Top pickup locations
st.markdown("### Top Pickup Locations by Rides")
top_pickups = df_f['Pickup Location'].value_counts().reset_index(name='count').rename(columns={'Pickup Location': 'pickup'}).head(10)
st.table(top_pickups)

# Auto insights (short)
st.markdown("---")
st.subheader("Auto-generated business insights")
insights = []
if len(rev_vehicle)>0:
    top_vehicle = rev_vehicle.iloc[0]
    insights.append(f"Top revenue vehicle: **{top_vehicle['Vehicle Type']}** contributing ₹{top_vehicle['revenue']:,.0f}. Focus growth/marketing on this category.")
if len(monthly)>0:
    peak_month_idx = monthly.loc[monthly['rides'].idxmax()]['month_name']
    insights.append(f"Peak month in current filter: **{peak_month_idx}** — consider aligning driver supply and promotions for this month.")
if total_rides > 0:
    cancel_by_driver_pct = (df_f[df_f['cancel_type']=='Cancelled by driver'].shape[0] / total_rides) * 100
    insights.append(f"Driver cancellations are {cancel_by_driver_pct:.1f}% of filtered rides — driver retention/allocation improvements may reduce churn.")
for it in insights:
    st.write("- " + it)

# Download filtered data
st.markdown("---")
csv = df_f.to_csv(index=False)
st.download_button(label="Download filtered data as CSV", data=csv, file_name='uber_filtered.csv', mime='text/csv')

st.markdown("#### Notes")
st.write("This dashboard uses the dataset `uber_ride_analytics_2024.csv`. Use the sidebar to filter by date, vehicle type and payment method.")
