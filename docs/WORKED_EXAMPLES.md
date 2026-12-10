
# Worked Examples — RAG and Confidence Gate

These examples demonstrate the expected behavior of the recommendation pipeline.
All threshold values and ticket details below are illustrative.

## 1. High-confidence recommendation

**Ticket**

- Priority: P3
- Description: Unable to access the company VPN.

**Retrieved evidence**

| Document ID | Resolution |
|---|---|
| KB-101 | Verify VPN credentials and reset the password if necessary. |
| KB-101 | Verify VPN credentials and reset the password if necessary. |
| KB-101 | Verify VPN credentials and reset the password if necessary. |

**Confidence signals**

| Signal | Value |
|---|---:|
| Classifier probability | 0.95 |
| Top-1 rerank score | 0.92 |
| Resolution agreement | 1.00 |

**Expected result**

- Confidence: High
- Human review: No
- Recommendation: Follow the VPN troubleshooting steps supported by KB-101.
- Citation: [KB-101]

**Why?**

All three confidence signals meet their high thresholds, and the ticket is not P1.

---

## 2. Medium-confidence recommendation

**Ticket**

- Priority: P2
- Description: Unable to connect to a shared office printer.

**Confidence signals**

| Signal | Value |
|---|---:|
| Classifier probability | 0.75 |
| Top-1 rerank score | 0.70 |
| Resolution agreement | 0.67 |

**Expected result**

- Confidence: Medium
- Human review: Yes
- Recommendation: Provide the available troubleshooting guidance, but require human review.

**Why?**

All three signals meet their medium thresholds, but at least one does not meet its high threshold.

---

## 3. Low-confidence recommendation

**Ticket**

- Priority: P3
- Description: Something is not working. Please help.

**Confidence signals**

| Signal | Value |
|---|---:|
| Classifier probability | 0.45 |
| Top-1 rerank score | 0.40 |
| Resolution agreement | 0.33 |

**Expected result**

- Confidence: Low
- Human review: Yes
- Recommendation: Use the safe fallback response and request additional information.

**Why?**

The confidence signals do not meet the medium thresholds. The system must avoid presenting an unsupported resolution as certain.

---

## 4. P1 mandatory human review

**Ticket**

- Priority: P1
- Description: Critical production server outage.

**Confidence signals**

| Signal | Value |
|---|---:|
| Classifier probability | 0.98 |
| Top-1 rerank score | 0.95 |
| Resolution agreement | 1.00 |

**Expected result**

- Confidence: High
- Human review: Yes
- Escalation: Mandatory.

**Why?**

P1 tickets always require human review, regardless of confidence.

---

## 5. Missing evidence and citation validation

**Scenario A: No retrieved evidence**

If the retriever returns an empty document list:

- Do not generate an evidence-based recommendation.
- Return the extractive fallback.
- Mark fallback as true.

**Scenario B: Invalid citation**

Suppose the retrieved evidence contains only KB-101, but the LLM returns:

`Restart the server. [KB-999]`

The citation validator must reject the response because KB-999 was not retrieved.

Expected behavior:

- Reject the unsupported response.
- Use the fallback response.
- Do not treat an invalid citation as verified evidence.

**Important limitation**

Citation ID validation confirms that a cited document was retrieved. It does not prove that the document actually supports every claim in the recommendation.
