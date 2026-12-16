# Unresolved issues

## ESS demand during stockouts

- **Issue and impact.** Sales stop when stock runs out. A forecast trained on those sales can underestimate demand and recommend too little stock.
- **Current handling.** Training retains the observed sales and uses past stockout signals. The dashboard and exports flag the limitation.
- **Why it remains unresolved.** This dataset has no observations of customer requests beyond available supply.
- **Future solution.** Record lost sales, customer requests, intraday inventory and replenishment times, then evaluate an uncensored-demand model against that evidence.

## HSS clinical validity

- **Issue and impact.** Holdout results measure performance on generated histories and exercise labels. The estimates cannot establish clinical performance.
- **Current handling.** The dashboard labels the scores as exercise estimates, reports missed events and false alarms, and reserves its flagged output for clinician review.
- **Why it remains unresolved.** The project has no approved clinical cohort, outcome adjudication or prospective validation.
- **Future solution.** Any clinical evaluation would require an approved study, clinician-defined outcomes, governance and calibration against appropriate data.
