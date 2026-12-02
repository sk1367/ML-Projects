# 7. Email Similarity

Naive Bayes on newsgroup posts, run on an easy topic pair (PC hardware vs hockey) and a hard one (PC vs Mac hardware). TF-IDF and the classifier are tuned together, a linear SVM gives a comparison, and the words that most separate each pair are listed.

| | |
|---|---|
| **Topic** | Naive Bayes |
| **Files** | [email_nb.py](email_nb.py) |
| **Libraries** | NumPy, scikit-learn |
| **Data** | 20 Newsgroups (downloaded by scikit-learn) |
| **Changes from the course version** | Easy and hard pairs; linear SVM comparison; telling words ranked by log-probability ratio. |

## Notes

- Headers, footers and quoted replies are removed, so the model cannot cheat by reading the newsgroup name or an email signature.

## Run it

From the top folder of the repo:

```bash
python -m projects.p07_email_similarity.email_nb
```

[Back to all projects](../../README.md)
