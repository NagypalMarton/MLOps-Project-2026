# data/

The project uses `hotel_bookings.csv`, tracked by DVC through
`hotel_bookings.csv.dvc`. Restore the exact source file without a Kaggle
account, private storage, or credentials:

```powershell
uv run python -m mlops_project.fetch_data
```

The command downloads a version-pinned public TidyTuesday copy of the Hotel
Booking Demand dataset and verifies the MD5 in the DVC pointer. The source
CSV is not committed to Git. The local Silo DVC remote is only for local
development and is not required to obtain the dataset in a fresh clone.
Downloaded CSVs, archives, and backup copies must also stay out of Git.
