-- oadr-cpep --cohort-sql-file  |  any OMOP cohort
--
-- Design matrix, long form: one row per person per measurement.
--
-- @schema@ is substituted before the query runs — from --schema when given, and
-- otherwise discovered from --cohort-id. That is what lets this one file serve every
-- arm of a federated run: the orchestrator hands all arms the same parameter table
-- and varies only the cohort, so a schema named here could only ever be right for one
-- of them. @ rather than $ or {{ }} because a $ is live in both Groovy and bash, and
-- {{ }} is how the platform marks a value it has not filled in yet.
--
-- Column names are exactly what cohort_data.pivot_measurements expects
-- (person_id / measurement_concept_id / value_as_number); concept_name and
-- domain_id ride along so the coefficient payloads can carry OMOP metadata, which
-- is how two sites match the same clinical entity without agreeing on column names.
--
-- The C-peptide AUC (2000000000) is EXCLUDED here: it is the target, and letting it
-- through would leak the outcome into the features.
SELECT m.person_id,
       m.measurement_concept_id,
       m.value_as_number,
       c.concept_name,
       c.domain_id
FROM @schema@.measurement m
LEFT JOIN @schema@.concept c
       ON c.concept_id = m.measurement_concept_id
WHERE m.value_as_number IS NOT NULL
  AND m.measurement_concept_id <> 2000000000
