from src.scorer import process_data
from src.dashboard import create_dashboard

input_path = "data/airline_responses.csv"
output_path = "data/scored_responses.csv"

df = process_data(input_path, output_path)
create_dashboard(df)

print("Scoring complete. Dashboard charts generated.")