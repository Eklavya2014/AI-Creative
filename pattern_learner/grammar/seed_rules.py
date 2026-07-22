"""
Curated foundational English grammar knowledge -- the "what it already
knows before it reads a single document" baseline. The system augments
this with statistically learned patterns (grammar/extractor.py) as it
ingests text, but starting from zero on things like "subject-verb
agreement exists" would be silly when this is well-established, citable
knowledge.

Each entry: (category, name, explanation, example).
"""

SEED_RULES: list[tuple[str, str, str, str]] = [
    # --- Parts of speech ---------------------------------------------------
    ("parts_of_speech", "noun", "A word that names a person, place, thing, or idea.", "The 'city' was loud."),
    ("parts_of_speech", "pronoun", "A word that stands in for a noun.", "'She' left before 'he' arrived."),
    ("parts_of_speech", "verb", "A word expressing an action, occurrence, or state of being.", "They 'run' every morning."),
    ("parts_of_speech", "adjective", "A word that modifies a noun or pronoun.", "The 'quiet' room."),
    ("parts_of_speech", "adverb", "A word that modifies a verb, adjective, or other adverb, often answering how/when/where/to what degree.", "She spoke 'quietly'."),
    ("parts_of_speech", "preposition", "A word that relates a noun/pronoun to another word, often indicating place, time, or direction.", "The book is 'on' the table."),
    ("parts_of_speech", "conjunction", "A word that connects words, phrases, or clauses.", "Bread 'and' butter."),
    ("parts_of_speech", "interjection", "A word or phrase expressing sudden emotion.", "'Wow', that's fast."),
    ("parts_of_speech", "article", "A determiner ('a', 'an', 'the') that specifies a noun as definite or indefinite.", "'The' dog chased 'a' ball."),

    # --- Sentence structure -------------------------------------------------
    ("sentence_structure", "basic_word_order", "Standard declarative English word order is Subject-Verb-Object (SVO).", "'She' 'reads' 'books'."),
    ("sentence_structure", "independent_clause", "A clause with a subject and predicate that can stand alone as a sentence.", "The rain stopped."),
    ("sentence_structure", "dependent_clause", "A clause with a subject and predicate that cannot stand alone; it depends on an independent clause.", "Because the rain stopped, we went outside."),
    ("sentence_structure", "compound_sentence", "Two independent clauses joined by a coordinating conjunction (FANBOYS: for, and, nor, but, or, yet, so) or a semicolon.", "I wanted to go, but it was raining."),
    ("sentence_structure", "complex_sentence", "An independent clause joined with one or more dependent clauses.", "Although it was raining, I went for a walk."),
    ("sentence_structure", "run_on_sentence", "An error where two independent clauses are joined without appropriate punctuation or a conjunction.", "Incorrect: 'I like tea I drink it daily.' Correct: 'I like tea; I drink it daily.'"),

    # --- Agreement -----------------------------------------------------------
    ("agreement", "subject_verb_agreement", "A verb must agree in number with its subject: singular subjects take singular verbs, plural subjects take plural verbs.", "'The dog barks.' / 'The dogs bark.'"),
    ("agreement", "compound_subject_and", "Compound subjects joined by 'and' generally take a plural verb.", "'Tom and Jerry are friends.'"),
    ("agreement", "compound_subject_or", "With subjects joined by 'or'/'nor', the verb agrees with the nearer subject.", "'Neither the dogs nor the cat is hungry.'"),
    ("agreement", "collective_nouns", "Collective nouns (team, family, committee) usually take a singular verb when acting as one unit.", "'The team wins the championship.'"),
    ("agreement", "pronoun_antecedent_agreement", "A pronoun must agree in number and gender with the noun it replaces (its antecedent).", "'Each student' must bring 'their' laptop." ),

    # --- Tense system --------------------------------------------------------
    ("tense", "simple_present", "Habitual actions, facts, or general truths.", "'She walks to work.'"),
    ("tense", "present_continuous", "Actions happening right now or temporary ongoing situations. Formed with am/is/are + verb-ing.", "'She is walking to work.'"),
    ("tense", "present_perfect", "Actions completed at an unspecified past time with present relevance. Formed with has/have + past participle.", "'She has walked to work.'"),
    ("tense", "present_perfect_continuous", "An action that started in the past and continues, emphasizing duration. Formed with has/have been + verb-ing.", "'She has been walking to work.'"),
    ("tense", "simple_past", "A completed action at a specific past time.", "'She walked to work.'"),
    ("tense", "past_continuous", "An ongoing action in the past, often interrupted by another. Formed with was/were + verb-ing.", "'She was walking to work when it rained.'"),
    ("tense", "past_perfect", "An action completed before another past action. Formed with had + past participle.", "'She had walked to work before it rained.'"),
    ("tense", "past_perfect_continuous", "A continuing action that was in progress before another past action. Formed with had been + verb-ing.", "'She had been walking for an hour when it rained.'"),
    ("tense", "simple_future", "An action that will happen. Formed with will/shall + base verb, or 'going to'.", "'She will walk to work.'"),
    ("tense", "future_continuous", "An ongoing action at a specific future time. Formed with will be + verb-ing.", "'She will be walking to work at 8am.'"),
    ("tense", "future_perfect", "An action that will be completed before a future point. Formed with will have + past participle.", "'She will have walked to work by 9am.'"),
    ("tense", "future_perfect_continuous", "A continuing action up to a future point. Formed with will have been + verb-ing.", "'By 9am she will have been walking for an hour.'"),

    # --- Articles & determiners -----------------------------------------------
    ("articles", "a_vs_an", "'A' precedes words starting with a consonant sound; 'an' precedes words starting with a vowel sound (based on sound, not spelling).", "'a university' (consonant /j/ sound) but 'an hour' (silent h)."),
    ("articles", "definite_vs_indefinite", "'The' is used for specific/known nouns; 'a/an' introduces a non-specific noun.", "'I saw a cat. The cat was black.'"),

    # --- Pronoun case ----------------------------------------------------------
    ("pronouns", "subject_object_case", "Subject pronouns (I, you, he, she, it, we, they) act as the subject; object pronouns (me, you, him, her, it, us, them) act as the object.", "'She gave the book to him.'"),
    ("pronouns", "possessive_pronouns", "Possessive pronouns (mine, yours, his, hers, ours, theirs) show ownership and stand alone; possessive adjectives (my, your, his, her, our, their) precede a noun.", "'This book is mine.' vs 'This is my book.'"),
    ("pronouns", "reflexive_pronouns", "Reflexive pronouns (myself, yourself, himself...) are used when the subject and object refer to the same entity.", "'She taught herself to code.'"),

    # --- Common confusions -------------------------------------------------------
    ("common_confusions", "its_vs_its_apostrophe", "'Its' is possessive; \"it's\" is a contraction of 'it is' or 'it has'.", "'The dog wagged its tail.' / \"It's raining.\""),
    ("common_confusions", "there_their_theyre", "'There' indicates place/existence; 'their' is possessive; \"they're\" is a contraction of 'they are'.", "\"They're going to their house over there.\""),
    ("common_confusions", "your_vs_youre", "'Your' is possessive; \"you're\" is a contraction of 'you are'.", "\"You're wearing your jacket.\""),
    ("common_confusions", "affect_vs_effect", "'Affect' is usually a verb (to influence); 'effect' is usually a noun (a result).", "'The rain will affect the game.' / 'The effect was noticeable.'"),
    ("common_confusions", "fewer_vs_less", "'Fewer' is used with countable nouns; 'less' is used with uncountable nouns.", "'Fewer apples, less water.'"),

    # --- Comparatives & superlatives ------------------------------------------
    ("comparison", "comparative_adjectives", "Short adjectives add '-er' (or use 'more' for longer ones) to compare two things.", "'faster' / 'more efficient'"),
    ("comparison", "superlative_adjectives", "Short adjectives add '-est' (or use 'most' for longer ones) to compare three or more things.", "'fastest' / 'most efficient'"),

    # --- Voice & mood ------------------------------------------------------------
    ("voice", "active_voice", "The subject performs the action.", "'The chef cooked the meal.'"),
    ("voice", "passive_voice", "The subject receives the action; formed with a form of 'be' + past participle, often with 'by'.", "'The meal was cooked by the chef.'"),
    ("mood", "conditional_zero", "Zero conditional: general truths / facts. If + present simple, present simple.", "'If you heat ice, it melts.'"),
    ("mood", "conditional_first", "First conditional: real/likely future situations. If + present simple, will + base verb.", "'If it rains, I will stay home.'"),
    ("mood", "conditional_second", "Second conditional: hypothetical/unlikely present or future. If + past simple, would + base verb.", "'If I won the lottery, I would travel.'"),
    ("mood", "conditional_third", "Third conditional: hypothetical past (didn't happen). If + past perfect, would have + past participle.", "'If I had studied, I would have passed.'"),

    # --- Punctuation ---------------------------------------------------------------
    ("punctuation", "comma_in_lists", "Use commas to separate three or more items in a list.", "'I bought apples, oranges, and pears.'"),
    ("punctuation", "oxford_comma", "The comma before the final conjunction in a list (style choice, but reduces ambiguity).", "'I thanked my parents, Beyoncé, and God.'"),
    ("punctuation", "apostrophes_possession", "Add 's to singular nouns, and an apostrophe alone to plural nouns ending in s, to show possession.", "'the cat's toy' / 'the cats' toys'"),
    ("punctuation", "semicolon_join", "A semicolon can join two closely related independent clauses without a conjunction.", "'I have a test tomorrow; I can't go out tonight.'"),
    ("punctuation", "colon_intro", "A colon introduces a list, explanation, or elaboration after a complete independent clause.", "'She had one goal: to win.'"),
    ("punctuation", "capitalization", "Capitalize the first word of a sentence, proper nouns, and the pronoun 'I'.", "'I visited Paris in June.'"),
]
