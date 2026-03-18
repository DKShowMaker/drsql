"""
Ported from RAT-SQL (ratsql/models/spider/spider_match_utils.py).
Schema linking and cell value linking for RESDSQL's preprocessed data format.
No dependency on RAT-SQL's schema objects or database connections —
uses RESDSQL's preprocessed JSON which already contains db_contents.
"""

import re
import string
import nltk.corpus

STOPWORDS = set(nltk.corpus.stopwords.words('english'))
PUNKS = set(a for a in string.punctuation)


def compute_schema_linking(question_tokens, column_tokens_list, table_tokens_list):
    """
    Compute schema linking between question tokens and schema items.

    Args:
        question_tokens: list of str, tokenized question words
        column_tokens_list: list of list of str, tokenized column names
            (flat list across all tables, excluding the * column at index 0)
        table_tokens_list: list of list of str, tokenized table names

    Returns:
        dict with keys:
            q_col_match: {f"{q_id},{col_id}": "CEM"|"CPM"}
            q_tab_match: {f"{q_id},{tab_id}": "TEM"|"TPM"}
    """
    def partial_match(x_list, y_list):
        x_str = " ".join(x_list)
        y_str = " ".join(y_list)
        if x_str in STOPWORDS or x_str in PUNKS:
            return False
        if re.match(rf"\b{re.escape(x_str)}\b", y_str):
            return True
        return False

    def exact_match(x_list, y_list):
        return " ".join(x_list) == " ".join(y_list)

    q_col_match = {}
    q_tab_match = {}

    col_id2list = {}
    for col_id, col_item in enumerate(column_tokens_list):
        col_id2list[col_id] = col_item

    tab_id2list = {}
    for tab_id, tab_item in enumerate(table_tokens_list):
        tab_id2list[tab_id] = tab_item

    n = 5
    while n > 0:
        for i in range(len(question_tokens) - n + 1):
            n_gram_list = question_tokens[i:i + n]
            n_gram = " ".join(n_gram_list)
            if len(n_gram.strip()) == 0:
                continue
            # exact match
            for col_id in col_id2list:
                if exact_match(n_gram_list, col_id2list[col_id]):
                    for q_id in range(i, i + n):
                        q_col_match[f"{q_id},{col_id}"] = "CEM"
            for tab_id in tab_id2list:
                if exact_match(n_gram_list, tab_id2list[tab_id]):
                    for q_id in range(i, i + n):
                        q_tab_match[f"{q_id},{tab_id}"] = "TEM"
            # partial match
            for col_id in col_id2list:
                if partial_match(n_gram_list, col_id2list[col_id]):
                    for q_id in range(i, i + n):
                        if f"{q_id},{col_id}" not in q_col_match:
                            q_col_match[f"{q_id},{col_id}"] = "CPM"
            for tab_id in tab_id2list:
                if partial_match(n_gram_list, tab_id2list[tab_id]):
                    for q_id in range(i, i + n):
                        if f"{q_id},{tab_id}" not in q_tab_match:
                            q_tab_match[f"{q_id},{tab_id}"] = "TPM"
        n -= 1
    return {"q_col_match": q_col_match, "q_tab_match": q_tab_match}


def compute_cell_value_linking(question_tokens, column_types_flat, db_contents_flat):
    """
    Compute cell value linking using RESDSQL's preprocessed db_contents.
    No database connection needed — db_contents are pre-extracted.

    Args:
        question_tokens: list of str, tokenized question words
        column_types_flat: list of str, column types (flat across all tables)
        db_contents_flat: list of list of str, matched db contents per column

    Returns:
        dict with keys:
            num_date_match: {f"{q_id},{col_id}": "NUMBER"|"TIME"}
            cell_match: {f"{q_id},{col_id}": "CELLMATCH"}
    """
    def isnumber(word):
        try:
            float(word)
            return True
        except:
            return False

    num_date_match = {}
    cell_match = {}

    for q_id, word in enumerate(question_tokens):
        if len(word.strip()) == 0:
            continue
        if word.lower() in STOPWORDS or word in PUNKS:
            continue

        num_flag = isnumber(word)

        for col_id in range(len(column_types_flat)):
            col_type = column_types_flat[col_id]
            contents = db_contents_flat[col_id]

            if num_flag:
                if col_type in ["number", "real", "integer", "int"]:
                    num_date_match[f"{q_id},{col_id}"] = "NUMBER"
                elif col_type in ["time", "date", "datetime"]:
                    num_date_match[f"{q_id},{col_id}"] = "TIME"
            else:
                # check if word appears in any of the pre-extracted db contents
                for content in contents:
                    if word.lower() in content.lower():
                        cell_match[f"{q_id},{col_id}"] = "CELLMATCH"
                        break

    return {"num_date_match": num_date_match, "cell_match": cell_match}
