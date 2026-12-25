"""The 50 hand-written queries of the retrieval comparison.

Each row is (id, type, question, filters, English translation or None).
"""


def _f(airline=None, date_from=None, date_to=None, cabin=None):
    pairs = {"airline": airline, "cabin": cabin, "date_from": date_from, "date_to": date_to}
    return {k: v for k, v in pairs.items() if v}


QUERIES = [
    # Paraphrased complaints: everyday wording that need not appear in a review.
    ("p01", "paraphrase", "my suitcase never showed up and nobody at the airline could tell me where it was", {}, None),
    ("p02", "paraphrase", "they cancelled my flight at the last minute and left me to sort out a hotel on my own", {}, None),
    ("p03", "paraphrase", "seats so cramped my knees were jammed into the one in front", {}, None),
    ("p04", "paraphrase", "gate staff were rude and talked down to passengers", {}, None),
    ("p05", "paraphrase", "charged a surprise fee at the airport because my carry-on was slightly too big", {}, None),
    ("p06", "paraphrase", "I have been waiting months to get my money back for a ticket", {}, None),
    ("p07", "paraphrase", "the food was cold and inedible on a long haul flight", {}, None),
    ("p08", "paraphrase", "the screen at my seat did not work for the whole journey", {}, None),
    ("p09", "paraphrase", "we sat on the tarmac for hours with no air conditioning and no explanation", {}, None),
    ("p10", "paraphrase", "bumped from a flight because they sold more tickets than there were seats", {}, None),
    ("p11", "paraphrase", "parents and young children were seated apart from each other", {}, None),
    ("p12", "paraphrase", "my bag arrived broken and the company refused to pay for it", {}, None),
    ("p13", "paraphrase", "impossible to reach anyone on the phone to change a booking", {}, None),
    ("p14", "paraphrase", "a delay made me miss my connection and I had to sleep in the terminal", {}, None),
    ("p15", "paraphrase", "the cabin crew went out of their way to look after a nervous or sick passenger", {}, None),
    ("p16", "paraphrase", "the toilets on board were filthy", {}, None),
    # Exact terms: aircraft types, product names, codes.
    ("e01", "exact", "A380 upper deck business class experience", {}, None),
    ("e02", "exact", "737 MAX seat comfort", {}, None),
    ("e03", "exact", "A321neo legroom", {}, None),
    ("e04", "exact", "QSuite privacy door", {}, None),
    ("e05", "exact", "EU261 compensation claim", {}, None),
    ("e06", "exact", "Q400 turboprop flight", {}, None),
    ("e07", "exact", "Spirit Big Front Seat", {}, None),
    ("e08", "exact", "bassinet seat for an infant", {}, None),
    ("e09", "exact", "TSA PreCheck missing from boarding pass", {}, None),
    ("e10", "exact", "kosher meal not loaded", {}, None),
    ("e11", "exact", "Avios redemption surcharges", {}, None),
    ("e12", "exact", "E190 cabin", {}, None),
    # Airline and date filters, passed to every method.
    ("f01", "filtered", "lost or delayed baggage on British Airways since 2023",
     _f("British Airways", "2023-01-01"), None),
    ("f02", "filtered", "Ryanair boarding pass and check-in fees in 2024",
     _f("Ryanair", "2024-01-01", "2024-12-31"), None),
    ("f03", "filtered", "Qatar Airways transfer experience in Doha during 2022",
     _f("Qatar Airways", "2022-01-01", "2022-12-31"), None),
    ("f04", "filtered", "Emirates premium economy seat", _f("Emirates"), None),
    ("f05", "filtered", "Lufthansa strike disruption in 2024",
     _f("Lufthansa", "2024-01-01", "2024-12-31"), None),
    ("f06", "filtered", "United Airlines refunds for cancellations during the 2020 pandemic",
     _f("United Airlines", "2020-03-01", "2020-12-31"), None),
    ("f07", "filtered", "Turkish Airlines Istanbul layover hotel",
     _f("Turkish Airlines"), None),
    ("f08", "filtered", "Qantas catering quality since 2023", _f("Qantas", "2023-01-01"), None),
    ("f09", "filtered", "Southwest Airlines meltdown cancellations December 2022 and January 2023",
     _f("Southwest Airlines", "2022-12-01", "2023-01-31"), None),
    ("f10", "filtered", "wheelchair assistance failures on American Airlines",
     _f("American Airlines"), None),
    ("f11", "filtered", "Singapore Airlines business class bed comfort", _f("Singapore Airlines"), None),
    ("f12", "filtered", "Air Canada rebooking after a missed connection in 2023",
     _f("Air Canada", "2023-01-01", "2023-12-31"), None),
    # Non-English questions against a mostly English corpus.
    ("n01", "non_english", "¿Perdieron el equipaje y nadie respondió a la reclamación?", {},
     "Was the luggage lost and nobody answered the claim?"),
    ("n02", "non_english", "Vol annulé sans remboursement", {}, "Flight cancelled without a refund"),
    ("n03", "non_english", "Unfreundliches Kabinenpersonal", {}, "Unfriendly cabin crew"),
    ("n04", "non_english", "Задержка рейса на несколько часов без объяснений", {},
     "Flight delayed for several hours without explanation"),
    ("n05", "non_english", "सीट बहुत तंग थी और पैर रखने की जगह नहीं थी", {},
     "The seat was very tight and there was no legroom"),
    # No answer expected: the corpus should hold nothing relevant.
    ("x01", "no_answer", "booking a passenger seat on a SpaceX rocket flight to Mars", {}, None),
    ("x02", "no_answer", "how good is the onboard casino with roulette tables", {}, None),
    ("x03", "no_answer", "Concorde supersonic flight reviews from 2023", _f(date_from="2023-01-01"), None),
    ("x04", "no_answer", "swimming pool on board the aircraft", {}, None),
    ("x05", "no_answer", "what is the airline's share price and dividend forecast", {}, None),
]
