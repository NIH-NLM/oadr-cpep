-- oadr-cpep --cohort-target-sql-file  |  any OMOP cohort
--
-- The outcome: C-peptide AUC 0-240 min, mixed-meal tolerance test, in nmol/L
-- (local concept 2000000000).
--
-- Note the units. The CSV path carries ng/mL, this one nmol/L, and the two differ by
-- a factor of 3.02 — so a responder threshold signed off against the CSVs is wrong
-- here. On this path it is 0.2, not 0.604.
--
-- @schema@ is substituted before the query runs: from --schema when given, otherwise
-- discovered from --cohort-id. See features_omop.sql for why it is not named here.
--
-- EXACTLY TWO COLUMNS, person key first: cohort_data.load_cohort renames them
-- positionally, so adding a column here silently mislabels the target.
SELECT person_id,
       value_as_number
FROM @schema@.measurement
WHERE measurement_concept_id = 2000000000
  AND value_as_number IS NOT NULL
