# Databricks notebook source
# MAGIC %md
# MAGIC # GMR AI Prospecting Tool - Setup
# MAGIC Creates all tables and populates seed data.

# COMMAND ----------

dbutils.widgets.text("catalog", "gmr_demo_catalog", "Unity Catalog Name")
dbutils.widgets.text("schema", "prospecting", "Schema Name")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

print(f"Setting up {CATALOG}.{SCHEMA}")

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.exclusion_list (
  business_name STRING,
  business_address STRING,
  reason STRING,
  added_date DATE
)
""")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.license_criteria (
  license_type STRING,
  license_code STRING,
  keywords ARRAY<STRING>,
  base_rate_per_capacity DOUBLE,
  entrance_fee_multiplier DOUBLE,
  min_capacity INT,
  max_capacity INT,
  description STRING
)
""")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.scored_businesses (
  id STRING,
  business_name STRING,
  business_address STRING,
  google_rating DOUBLE,
  price_level STRING,
  google_category STRING,
  owner_name STRING,
  phone STRING,
  email STRING,
  website STRING,
  capacity_estimate INT,
  sqft_estimate INT,
  is_chain BOOLEAN,
  chain_name STRING,
  license_scores STRING,
  best_license_type STRING,
  best_license_code STRING,
  best_license_score INT,
  gmr_value DOUBLE,
  ai_cost DOUBLE,
  input_tokens INT,
  output_tokens INT,
  enrichment_summary STRING,
  reasoning STRING,
  duration_seconds DOUBLE,
  created_at TIMESTAMP
)
""")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.enrichment_cache (
  business_name STRING,
  business_address STRING,
  source STRING,
  raw_data STRING,
  fetched_at TIMESTAMP
)
""")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.batch_staging (
  batch_id STRING,
  business_name STRING,
  business_address STRING
)
""")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.batch_results (
  batch_id STRING,
  id STRING,
  business_name STRING,
  business_address STRING,
  status STRING,
  google_rating DOUBLE,
  price_level STRING,
  google_category STRING,
  owner_name STRING,
  phone STRING,
  website STRING,
  capacity_estimate INT,
  sqft_estimate INT,
  is_chain BOOLEAN,
  chain_name STRING,
  license_scores STRING,
  best_license_type STRING,
  best_license_code STRING,
  best_license_score INT,
  gmr_value DOUBLE,
  ai_cost DOUBLE,
  input_tokens INT,
  output_tokens INT,
  enrichment_summary STRING,
  reasoning STRING,
  error STRING,
  created_at TIMESTAMP
)
""")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.batch_runs (
  batch_id STRING,
  batch_name STRING,
  status STRING,
  total_businesses INT,
  completed INT,
  excluded INT,
  failed INT,
  total_gmr_value DOUBLE,
  total_ai_cost DOUBLE,
  total_input_tokens BIGINT,
  total_output_tokens BIGINT,
  started_at TIMESTAMP,
  finished_at TIMESTAMP,
  config STRING
)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Seed Data: Exclusion List

# COMMAND ----------

spark.sql(f"""
MERGE INTO {CATALOG}.{SCHEMA}.exclusion_list AS target
USING (
  SELECT * FROM VALUES
    ('Hard Rock Cafe Times Square', '1501 Broadway, New York, NY 10036', 'already_licensed', DATE '2024-06-01'),
    ('House of Blues Chicago', '329 N Dearborn St, Chicago, IL 60654', 'already_licensed', DATE '2024-06-01'),
    ('The Bluebird Cafe', '4104 Hillsboro Pike, Nashville, TN 37215', 'already_licensed', DATE '2024-03-15'),
    ('Ryman Auditorium', '116 Rep. John Lewis Way N, Nashville, TN 37219', 'already_licensed', DATE '2024-03-15'),
    ('Madison Square Garden', '4 Pennsylvania Plaza, New York, NY 10001', 'already_licensed', DATE '2024-01-01'),
    ('Coyote Ugly Nashville', '154 2nd Ave N, Nashville, TN 37201', 'in_pipeline', DATE '2025-02-01'),
    ('BB Kings Blues Club', '152 2nd Ave N, Nashville, TN 37201', 'in_pipeline', DATE '2025-02-01'),
    ('The Bitter End', '147 Bleecker St, New York, NY 10012', 'in_pipeline', DATE '2025-02-15'),
    ('Whiskey Bent Saloon', '306 Broadway, Nashville, TN 37201', 'in_pipeline', DATE '2025-02-15'),
    ('Spotify USA Inc', '4 World Trade Center, New York, NY 10007', 'background_music_provider', DATE '2025-01-15'),
    ('SiriusXM', '1221 Avenue of the Americas, New York, NY 10020', 'background_music_provider', DATE '2025-01-15'),
    ('Mood Media', '2100 S IH 35 Frontage Rd, Austin, TX 78704', 'background_music_provider', DATE '2025-01-15')
  AS source(business_name, business_address, reason, added_date)
) AS source
ON target.business_name = source.business_name AND target.business_address = source.business_address
WHEN NOT MATCHED THEN INSERT *
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Seed Data: License Rate Table

# COMMAND ----------

spark.sql(f"""
MERGE INTO {CATALOG}.{SCHEMA}.license_criteria AS target
USING (
  SELECT * FROM VALUES
    ('Nightlife Entertainment Venue', 'NEV', ARRAY('DJ', 'karaoke', 'live band', 'dance floor', 'cover charge', 'nightclub', 'live music', 'live entertainment'), 8.41, 1.5, 50, 2000, 'Nightclubs, karaoke bars, venues with DJs, live bands, or dance floors'),
    ('Bars and Restaurants', 'BAR', ARRAY('bar', 'restaurant', 'background music', 'jukebox', 'pub', 'tavern', 'grill'), 4.20, 1.0, 20, 500, 'Bars and restaurants with background music or jukebox'),
    ('Casino', 'CAS', ARRAY('casino', 'gaming', 'slots', 'poker', 'gambling'), 12.00, 1.0, 100, 5000, 'Casinos and gaming establishments'),
    ('Concert Venue', 'CON', ARRAY('concert', 'amphitheater', 'arena', 'festival', 'music hall', 'theater'), 15.00, 1.0, 200, 50000, 'Concert halls, amphitheaters, arenas, and festival grounds'),
    ('Adult Entertainment', 'ADT', ARRAY('adult', 'gentlemens club', 'strip', 'cabaret'), 10.00, 1.0, 50, 500, 'Adult entertainment venues'),
    ('Fitness / Dance Studio', 'FIT', ARRAY('gym', 'fitness', 'dance studio', 'yoga', 'spin class', 'crossfit'), 3.50, 1.0, 20, 300, 'Gyms, fitness centers, and dance studios'),
    ('Retail', 'RET', ARRAY('retail', 'store', 'shop', 'mall', 'boutique'), 2.00, 1.0, 10, 1000, 'Retail stores and shopping centers'),
    ('Hotel / Lodging', 'HOT', ARRAY('hotel', 'motel', 'resort', 'lobby music', 'inn', 'lodge'), 5.00, 1.0, 50, 2000, 'Hotels, motels, and resorts with music in common areas')
  AS source(license_type, license_code, keywords, base_rate_per_capacity, entrance_fee_multiplier, min_capacity, max_capacity, description)
) AS source
ON target.license_type = source.license_type
WHEN NOT MATCHED THEN INSERT *
""")

# COMMAND ----------

spark.sql(f"SELECT * FROM {CATALOG}.{SCHEMA}.exclusion_list")

# COMMAND ----------

spark.sql(f"SELECT license_type, license_code, base_rate_per_capacity, entrance_fee_multiplier FROM {CATALOG}.{SCHEMA}.license_criteria")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Complete
# MAGIC Tables created and seeded. Ready to run the pipeline.
