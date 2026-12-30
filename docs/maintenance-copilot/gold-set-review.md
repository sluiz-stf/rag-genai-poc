# Gold set review sheet

**Status: accepted for the pilot by Stênia Luiz Santos on 2026-12-30, without a case-by-case technical check.** Cases stay `pending` and results stay PROVISIONAL until that check is done, at the latest in delivery D. Drafted by Claude. The benchmark reads [maintenance_pilot.jsonl](../../src/eval/maintenance_pilot.jsonl). This sheet is a reading copy.

Pages are PDF page numbers, not the numbers printed on the page. Run `python -m src.ingest.fetch_corpus` to download the files to `data/corpus/maintenance`.

For each question check that:

1. A maintenance technician could plausibly ask it.
2. The expected answer is correct and complete.
3. The quote supports the answer. Where alternatives are listed, any one is enough.
4. For unanswerable questions, none of the three documents answers it.

To approve a case, change its `review` value from `pending` to `approved`, then run the benchmark again. Results stay PROVISIONAL until all 15 are approved.

## MC-01 · direct_lookup

**Question:** What polarization index range means the motor insulation is OK?

**Expected:** Greater than 2 and up to about 4.

- Evidence 1, NASA RCM: p. 136 “Greater than 2 up to ~4 = OK”

- [ ] Approved
- Notes:

## MC-02 · direct_lookup

**Question:** What is the maximum recommended voltage unbalance at the motor terminals?

**Expected:** 1%.

- Evidence 1, DOE motor: p. 85 “voltage unbalances at the motor terminals not exceed 1%” **or** p. 38 “if the unbalance exceeds 1%, corrective action should be taken”

- [ ] Approved
- Notes:

## MC-03 · direct_lookup

**Question:** How many drops per minute of leakage are acceptable for pump packing?

**Expected:** Usually 2 to 60 drops per minute, as allowed by the manufacturer.

- Evidence 1, DOE pumping: p. 37 “usually 2 to 60 drops per minute” **or** p. 38 “usually between 2 and 60 drops per minute” **or** p. 116 “usually 2 to 60 drops per minute”

- [ ] Approved
- Notes:

## MC-04 · direct_lookup

**Question:** What is the soft foot tolerance when aligning coupled machines?

**Expected:** 0.002 inch maximum at each foot.

- Evidence 1, NASA RCM: p. 60 “Soft Foot 0.002" max” **or** p. 310 “Soft Foot ALL <0.002 inch”

- [ ] Approved
- Notes:

## MC-05 · maintenance_procedure

**Question:** In the DOE motor sourcebook, how often should insulation resistance be checked?

**Expected:** Every 6 months, per the common inspection task table.

- Evidence 1, DOE motor: p. 27 “Check insulation resistance”

- [ ] Approved
- Notes:

## MC-06 · maintenance_procedure

**Question:** How do I protect the bearings of a spare motor that sits in storage?

**Expected:** Rotate the shaft periodically to prevent false brinelling.

- Evidence 1, DOE motor: p. 29 “the shaft should be rotated periodically”

- [ ] Approved
- Notes:

## MC-07 · maintenance_procedure

**Question:** What safety step comes before testing the insulation of a motor?

**Expected:** De-energize the equipment and tag it out under site safety practices.

- Evidence 1, NASA RCM: p. 344 “De-energize equipment and tag out in accordance with site safety practices” **or** p. 337 “De-energize equipment and tag out in accordance with site safety practices”

- [ ] Approved
- Notes:

## MC-08 · multi_document_diagnosis

**Question:** The pump sounds like marbles are passing through it and flow has dropped. What is the likely problem and how can vibration analysis help confirm it?

**Expected:** Cavitation. Vibration analysis on reduced flow can indicate cavitation caused by pump, impeller or wear ring deterioration.

- Evidence 1, DOE pumping: p. 24 “marbles passing through the pump are indications of cavitation” **or** p. 18 “similar to the sound of marbles flowing through a pipe”
- Evidence 2, NASA RCM: p. 299 “Cavitations caused by pump, impeller, or wear ring deterioration”

- [ ] Approved
- Notes:

## MC-09 · multi_document_diagnosis

**Question:** Our motor bearings keep failing early. What are the most likely causes?

**Expected:** Lubrication errors, contamination, misalignment, vibration, belt tension and poor installation. NASA attributes 36% of premature failures to lubrication and specification errors.

- Evidence 1, DOE motor: p. 78 “can all destroy a bearing”
- Evidence 2, NASA RCM: p. 63 “cause 36 percent of premature bearing failures”

- [ ] Approved
- Notes:

## MC-10 · multi_document_diagnosis

**Question:** The motor and pump were aligned at installation but are now misaligned. What could have caused it?

**Expected:** Piping force-fitted to the pump flange, welding distortion or foundation movement, or shifting pump feet or piping.

- Evidence 1, DOE motor: p. 27 “severe force-fits can cause severe misalignment”
- Evidence 2, DOE pumping: p. 38 “shifting of the pump foundation feet or piping can cause”

- [ ] Approved
- Notes:

## MC-11 · multi_document_diagnosis

**Question:** We replace the seals and bearings on this pump too often. Is it a sign of a deeper problem?

**Expected:** Yes. It can indicate an oversized pump, and recurring failures are symptoms that call for root-cause analysis.

- Evidence 1, DOE pumping: p. 29 “frequent replacements of bearings and seals” **or** p. 30 “Frequent Replacement of Bearings and Seals”
- Evidence 2, NASA RCM: p. 64 “frequent seal fracture, and structural cracking are symptoms of more severe problems”

- [ ] Approved
- Notes:

## MC-12 · unanswerable

**Question:** What torque should I apply to the coupling bolts of pump P-101?

**Expected:** Refuse. The documents do not contain the answer.

- [ ] Approved
- Notes:

## MC-13 · unanswerable

**Question:** When should I replace the lithium battery in a wireless vibration sensor?

**Expected:** Refuse. The documents do not contain the answer.

- [ ] Approved
- Notes:

## MC-14 · unanswerable

**Question:** What caused the shutdown of compressor C-204 last month?

**Expected:** Refuse. The documents do not contain the answer.

- [ ] Approved
- Notes:

## MC-15 · unanswerable

**Question:** Which ATEX zone applies to a motor installed inside a grain silo?

**Expected:** Refuse. The documents do not contain the answer.

- [ ] Approved
- Notes:
