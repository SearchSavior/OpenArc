"""Span/context cases for number and date parsing (shared by the golden generator)."""
NUMBER_CASES = [
    ("1 234,50 EUR", "Total due: 1 234,50 EUR", None), ("1,234.50", "", None), ("1.234,50", "", None), ("1,250", "", None),
    ("1,250", "Price $3.99 and $12.50", None), ("1,250", "Prix: 12,50 €", None), ("1.250", "locale: de", None),
    ("€1,250", "", None), ("$1,250", "", None), ("12,50", "", None), ("12.5%", "", None), ("4 %", "", None),
    ("-42", "", None), ("(1,000.00)", "", None), ("-(5)", "", None), ("+7", "", None), ("3k", "", None),
    ("3k", "revenue was strong", None), ("$3k", "", None), ("2.5 million", "", None), ("1,5 Mio", "", None),
    ("12 crore", "", None), ("₹12,34,567", "", None), ("12,34,567", "salary in INR", None), ("1.234.567", "", None),
    ("1,234,567", "", None), ("1 234 567", "", None), ("1'234.50", "CHF", None), ("¥1,200", "", None),
    ("¥1.200", "", None), ("R$ 1.200,50", "", None), ("zł 99,99", "", None), ("3 Billion", "", None),
    ("3 billion", "", None), ("five", "", None), ("12abc", "", None), ("1.2.3", "", None), ("0,5", "", None),
    ("1,23", "", None), ("100", "", "EUR"), ("1,250", "", "$"), ("1.5bn", "price list", None), ("7m", "", None),
    ("1 000,5", "", None), ("−3,2", "", None), ("1 234", "", None), ("12 000 €", "", None),
    ("1.000", '<?xml version="1.0"?> amount', None), ("2,000.5", "lang=fr", None), ("30 тыс", "", None),
    ("1,000", "locale: en-us", None),
]
DATE_CASES = [
    ("03/04/2026", "Pay before 03/04/2026 (day/month/year)"), ("03/04/2026", ""), ("13/04/2026", ""),
    ("04/13/2026", ""), ("03/04/2026", "Issued 25/12/2025"), ("03/04/2026", "issued 12/25/2025"),
    ("03/04/2026", "locale: en-US"), ("03/04/2026", "langue: fr"), ("2026-04-03", ""), ("2026.4.3", ""),
    ("3.4.26", "Issued 25.12.2025"), ("3.4.26", ""), ("20 octobre 2026", ""), ("Oct 20th, 2026", ""),
    ("Tue, 20 Oct 2026", ""), ("segunda-feira, 20 de outubro de 2026", ""), ("2026年10月20日", ""),
    ("2026년 10월 20일", ""), ("20 мая 2026", ""), ("2026-04-03T14:30", ""), ("2026-04-03 9:05:00Z", ""),
    ("31/02/2026", ""), ("next Tuesday", ""), ("2026-13-01", ""), ("15 de março de 2026", ""), ("1. Mai 2026", ""),
    ("Sept 3 2026", ""), ("03-04-2026", "mm/dd/yyyy"), ("3/4/26", "on 20 octobre 2026 and"),
]
