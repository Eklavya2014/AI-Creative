"""
Curated foundational English grammar knowledge -- the "what it already
knows before it reads a single document" baseline. The system augments
this with statistically learned patterns (grammar/extractor.py) as it
ingests text, but starting from zero on things like "subject-verb
agreement exists" would be silly when this is well-established, citable
knowledge.

Each entry is a 6-tuple:

    (category, name, explanation, example, counter_example, pattern)

  * `example` -- correct usage.
  * `counter_example` -- the corresponding *error*, written as
    "Not: ..." . Half of what makes a grammar rule usable is knowing what
    violating it looks like; a knowledge base that only ever shows correct
    sentences can't be used to check anything. `evaluation.py`-style checks
    and any future rule-based scorer need both poles.
  * `pattern` -- the rule's shape in a compact notation (POS tags and slot
    names, e.g. "if + past simple, would + BASE"), so a rule can be matched
    against the POS sequences that `grammar/extractor.py` learns rather than
    only read by a human.

Either field may be "" where it genuinely doesn't apply (a part-of-speech
definition has no counter-example).

SEED_VERSION is checked by `store.ensure_seeded`. **Bump it whenever this
file changes** -- databases record the version they were seeded at, and
re-sync only when it differs. Before versioning existed, seeding was
once-only, so every rule added here after a database's first run was
silently never inserted.
"""

SEED_VERSION = 2

SEED_RULES: list[tuple[str, str, str, str, str, str]] = [
    # --- Parts of speech ---------------------------------------------------
    ("parts_of_speech", "noun", "A word that names a person, place, thing, or idea.", "The 'city' was loud.", "", "NOUN"),
    ("parts_of_speech", "proper_noun", "The name of a specific person, place, or organisation. Always capitalised.", "'Paris' is in 'France'.", "Not: 'i visited paris in june.'", "PROPN"),
    ("parts_of_speech", "pronoun", "A word that stands in for a noun.", "'She' left before 'he' arrived.", "", "PRON"),
    ("parts_of_speech", "verb", "A word expressing an action, occurrence, or state of being.", "They 'run' every morning.", "", "VERB"),
    ("parts_of_speech", "auxiliary_verb", "A helping verb (be, have, do, and the modals) that combines with a main verb to build tense, voice, questions, and negation.", "She 'has' finished. 'Do' you know?", "Not: 'She has finish.'", "AUX + VERB"),
    ("parts_of_speech", "adjective", "A word that modifies a noun or pronoun.", "The 'quiet' room.", "", "ADJ + NOUN"),
    ("parts_of_speech", "adverb", "A word that modifies a verb, adjective, or other adverb, often answering how/when/where/to what degree.", "She spoke 'quietly'.", "Not: 'She spoke quiet.'", "VERB + ADV"),
    ("parts_of_speech", "preposition", "A word that relates a noun/pronoun to another word, often indicating place, time, or direction.", "The book is 'on' the table.", "", "ADP + NOUN"),
    ("parts_of_speech", "conjunction", "A word that connects words, phrases, or clauses.", "Bread 'and' butter.", "", "X CCONJ Y"),
    ("parts_of_speech", "interjection", "A word or phrase expressing sudden emotion.", "'Wow', that's fast.", "", "INTJ"),
    ("parts_of_speech", "article", "A determiner ('a', 'an', 'the') that specifies a noun as definite or indefinite.", "'The' dog chased 'a' ball.", "", "DET + NOUN"),
    ("parts_of_speech", "determiner", "A word before a noun that fixes its reference: articles, demonstratives (this, those), possessives (my, their), and quantifiers (some, many).", "'These' books are 'my' favourites.", "", "DET + NOUN"),

    # --- Sentence structure -------------------------------------------------
    ("sentence_structure", "basic_word_order", "Standard declarative English word order is Subject-Verb-Object (SVO).", "'She' 'reads' 'books'.", "Not: 'Reads she books.'", "NOUN(subj) VERB NOUN(obj)"),
    ("sentence_structure", "every_sentence_needs_a_verb", "A complete sentence must contain a finite verb; a phrase without one is a fragment.", "'The tall man in the grey coat waited.'", "Not: 'The tall man in the grey coat.'", "SUBJECT + FINITE VERB"),
    ("sentence_structure", "independent_clause", "A clause with a subject and predicate that can stand alone as a sentence.", "The rain stopped.", "", "SUBJ + VERB"),
    ("sentence_structure", "dependent_clause", "A clause with a subject and predicate that cannot stand alone; it depends on an independent clause.", "Because the rain stopped, we went outside.", "Not: 'Because the rain stopped.' (on its own)", "SCONJ + SUBJ + VERB"),
    ("sentence_structure", "compound_sentence", "Two independent clauses joined by a coordinating conjunction (FANBOYS: for, and, nor, but, or, yet, so) or a semicolon.", "I wanted to go, but it was raining.", "", "CLAUSE , CCONJ CLAUSE"),
    ("sentence_structure", "complex_sentence", "An independent clause joined with one or more dependent clauses.", "Although it was raining, I went for a walk.", "", "SCONJ CLAUSE , CLAUSE"),
    ("sentence_structure", "run_on_sentence", "An error where two independent clauses are joined without appropriate punctuation or a conjunction.", "'I like tea; I drink it daily.'", "Not: 'I like tea I drink it daily.'", "CLAUSE ; CLAUSE"),
    ("sentence_structure", "comma_splice", "An error where two independent clauses are joined by only a comma. Use a semicolon, a full stop, or add a conjunction.", "'It was late, so we left.'", "Not: 'It was late, we left.'", "CLAUSE , CCONJ CLAUSE"),
    ("sentence_structure", "relative_clause", "A clause introduced by who/whom/whose/which/that that modifies a noun.", "'The book that I borrowed was long.'", "Not: 'The book what I borrowed was long.'", "NOUN + PRON(rel) + CLAUSE"),
    ("sentence_structure", "restrictive_vs_nonrestrictive", "A restrictive relative clause identifies which one and takes no commas; a non-restrictive one adds extra information and is set off by commas.", "'Students who cheat fail.' vs 'My brother, who lives in Rome, called.'", "Not: 'Students, who cheat, fail.' (if only the cheaters fail)", "NOUN + [, CLAUSE ,] | NOUN + CLAUSE"),
    ("sentence_structure", "question_formation", "Yes/no questions invert the subject and auxiliary; if there's no auxiliary, add do/does/did and keep the main verb in its base form.", "'Did she leave?' / 'Is he ready?'", "Not: 'Did she left?'", "AUX + SUBJ + BASE VERB ?"),
    ("sentence_structure", "imperative", "A command or request. The subject 'you' is understood and left out, and the verb is in its base form.", "'Close the door.' / 'Please wait here.'", "Not: 'You closes the door.' (as a command)", "BASE VERB + OBJECT"),
    ("sentence_structure", "there_is_there_are", "In 'there is/are' sentences the verb agrees with the noun that follows it, not with 'there'.", "'There is one book.' / 'There are three books.'", "Not: 'There is three books.'", "there + BE(agrees with following NOUN)"),
    ("sentence_structure", "parallel_structure", "Items in a list or comparison should share the same grammatical form.", "'She likes swimming, running, and cycling.'", "Not: 'She likes swimming, running, and to cycle.'", "X-ing, X-ing, and X-ing"),
    ("sentence_structure", "dangling_modifier", "An introductory modifying phrase must describe the subject of the main clause.", "'Walking home, I saw the moon.'", "Not: 'Walking home, the moon was bright.'", "MODIFIER , SUBJ(modified) + VERB"),

    # --- Agreement -----------------------------------------------------------
    ("agreement", "subject_verb_agreement", "A verb must agree in number with its subject: singular subjects take singular verbs, plural subjects take plural verbs.", "'The dog barks.' / 'The dogs bark.'", "Not: 'The dogs barks.'", "NOUN(sg) + VERB(-s) | NOUN(pl) + VERB(base)"),
    ("agreement", "agreement_across_phrases", "The verb agrees with the head of the subject, not with a noun that merely sits closer to it inside an intervening phrase.", "'The box of apples is heavy.'", "Not: 'The box of apples are heavy.'", "NOUN(head) + [PP] + VERB(agrees with head)"),
    ("agreement", "compound_subject_and", "Compound subjects joined by 'and' generally take a plural verb.", "'Tom and Jerry are friends.'", "Not: 'Tom and Jerry is friends.'", "NOUN and NOUN + VERB(pl)"),
    ("agreement", "compound_subject_or", "With subjects joined by 'or'/'nor', the verb agrees with the nearer subject.", "'Neither the dogs nor the cat is hungry.'", "Not: 'Neither the dogs nor the cat are hungry.'", "NOUN or NOUN(nearest) + VERB(agrees with nearest)"),
    ("agreement", "collective_nouns", "Collective nouns (team, family, committee) take a singular verb when the group acts as one unit.", "'The team wins the championship.'", "Not: 'The team win the championship.' (in American usage)", "NOUN(collective) + VERB(sg)"),
    ("agreement", "indefinite_pronouns_singular", "Indefinite pronouns ending in -one, -body, -thing (everyone, nobody, something), plus each and either, are grammatically singular.", "'Everyone is here.' / 'Each of the boys was late.'", "Not: 'Everyone are here.'", "PRON(indef) + VERB(sg)"),
    ("agreement", "pronoun_antecedent_agreement", "A pronoun must match the noun it replaces (its antecedent) in number and person.", "'The students brought their laptops.'", "Not: 'The students brought its laptops.'", "NOUN(antecedent) ... PRON(matching)"),
    ("agreement", "singular_they", "'They/their' is also standard as a singular pronoun for a person of unknown or unspecified gender, and takes a plural verb form.", "'Each student must bring their laptop.' / 'Someone left their coat.'", "Not: 'Each student must bring theirs laptop.'", "PRON(indef sg) ... their + NOUN"),

    # --- Tense system --------------------------------------------------------
    ("tense", "simple_present", "Habitual actions, facts, or general truths.", "'She walks to work.'", "Not: 'She walk to work.'", "SUBJ + VERB(+s for 3sg)"),
    ("tense", "present_continuous", "Actions happening right now or temporary ongoing situations. Formed with am/is/are + verb-ing.", "'She is walking to work.'", "Not: 'She is walk to work.'", "SUBJ + BE + VERB-ing"),
    ("tense", "present_perfect", "Actions completed at an unspecified past time with present relevance. Formed with has/have + past participle.", "'She has walked to work.'", "Not: 'She has walk to work.'", "SUBJ + HAVE + PAST PARTICIPLE"),
    ("tense", "present_perfect_continuous", "An action that started in the past and continues, emphasizing duration. Formed with has/have been + verb-ing.", "'She has been walking to work.'", "Not: 'She has being walking to work.'", "SUBJ + HAVE + been + VERB-ing"),
    ("tense", "simple_past", "A completed action at a specific past time.", "'She walked to work.'", "Not: 'She has walked to work yesterday.'", "SUBJ + VERB(-ed/irregular)"),
    ("tense", "past_continuous", "An ongoing action in the past, often interrupted by another. Formed with was/were + verb-ing.", "'She was walking to work when it rained.'", "Not: 'She was walk to work when it rained.'", "SUBJ + was/were + VERB-ing"),
    ("tense", "past_perfect", "An action completed before another past action. Formed with had + past participle.", "'She had walked to work before it rained.'", "Not: 'She had walk to work before it rained.'", "SUBJ + had + PAST PARTICIPLE"),
    ("tense", "past_perfect_continuous", "A continuing action that was in progress before another past action. Formed with had been + verb-ing.", "'She had been walking for an hour when it rained.'", "Not: 'She had been walk for an hour.'", "SUBJ + had been + VERB-ing"),
    ("tense", "simple_future", "An action that will happen. Formed with will/shall + base verb, or 'going to'.", "'She will walk to work.'", "Not: 'She will walks to work.'", "SUBJ + will + BASE VERB"),
    ("tense", "future_continuous", "An ongoing action at a specific future time. Formed with will be + verb-ing.", "'She will be walking to work at 8am.'", "Not: 'She will being walking at 8am.'", "SUBJ + will be + VERB-ing"),
    ("tense", "future_perfect", "An action that will be completed before a future point. Formed with will have + past participle.", "'She will have walked to work by 9am.'", "Not: 'She will have walk to work by 9am.'", "SUBJ + will have + PAST PARTICIPLE"),
    ("tense", "future_perfect_continuous", "A continuing action up to a future point. Formed with will have been + verb-ing.", "'By 9am she will have been walking for an hour.'", "Not: 'By 9am she will have been walk for an hour.'", "SUBJ + will have been + VERB-ing"),
    ("tense", "tense_consistency", "Keep tense consistent within a passage unless the time frame genuinely changes.", "'He opened the door and looked inside.'", "Not: 'He opened the door and looks inside.'", "VERB(past) ... VERB(past)"),
    ("tense", "irregular_past_forms", "Many common verbs form the past tense and past participle irregularly rather than with -ed, and the two forms are often different.", "'go / went / gone', 'see / saw / seen', 'eat / ate / eaten'", "Not: 'I have went.' / 'I seen it.'", "BASE / PAST / PAST PARTICIPLE"),

    # --- Modality -------------------------------------------------------------
    ("modals", "modal_plus_base_verb", "Modal verbs (can, could, may, might, must, shall, should, will, would) are always followed by the base form -- never 'to', never -s, never -ed.", "'She can swim.' / 'He must go.'", "Not: 'She can to swim.' / 'He musts go.'", "MODAL + BASE VERB"),
    ("modals", "ability_can_could", "'Can' expresses present ability or permission; 'could' expresses past ability or a more tentative present request.", "'I can lift it.' / 'Could you help me?'", "Not: 'I can lifted it.'", "can/could + BASE VERB"),
    ("modals", "obligation_must_should", "'Must' expresses strong obligation or near-certainty; 'should' expresses advice or expectation.", "'You must stop at a red light.' / 'You should rest.'", "Not: 'You should to rest.'", "must/should + BASE VERB"),
    ("modals", "possibility_may_might", "'May' and 'might' express possibility; 'may' also grants permission.", "'It may rain later.' / 'You may leave.'", "Not: 'It may rains later.'", "may/might + BASE VERB"),

    # --- Verb complements -------------------------------------------------------
    ("verb_forms", "gerund_after_preposition", "A verb directly following a preposition takes the -ing (gerund) form.", "'She is good at drawing.' / 'Thanks for coming.'", "Not: 'She is good at draw.'", "ADP + VERB-ing"),
    ("verb_forms", "infinitive_after_certain_verbs", "Some verbs (want, decide, hope, need, promise, agree) take a to-infinitive complement.", "'They decided to leave.'", "Not: 'They decided leaving.'", "VERB + to + BASE VERB"),
    ("verb_forms", "gerund_after_certain_verbs", "Other verbs (enjoy, avoid, finish, suggest, mind, practise) take a gerund complement.", "'She enjoys reading.'", "Not: 'She enjoys to read.'", "VERB + VERB-ing"),
    ("verb_forms", "participle_vs_past_tense", "The past participle (not the simple past) follows have/has/had and the passive 'be'.", "'I have written the letter.'", "Not: 'I have wrote the letter.'", "HAVE/BE + PAST PARTICIPLE"),

    # --- Articles & determiners -----------------------------------------------
    ("articles", "a_vs_an", "'A' precedes words starting with a consonant sound; 'an' precedes words starting with a vowel sound (based on sound, not spelling).", "'a university' (consonant /j/ sound) but 'an hour' (silent h).", "Not: 'an university' / 'a hour'", "a + C-sound | an + V-sound"),
    ("articles", "definite_vs_indefinite", "'The' is used for specific/known nouns; 'a/an' introduces a non-specific noun.", "'I saw a cat. The cat was black.'", "Not: 'I saw the cat.' (when introducing it for the first time)", "a/an (first mention) -> the (later mention)"),
    ("articles", "no_article_with_plurals_and_uncountables", "General statements about plural or uncountable nouns take no article.", "'Dogs bark.' / 'Water freezes at 0 degrees.'", "Not: 'The dogs bark.' (as a general truth)", "NOUN(pl/uncount) + VERB"),
    ("articles", "countable_vs_uncountable", "Countable nouns take a/an, plurals, and many/few; uncountable nouns take no a/an, no plural, and much/little.", "'many books' / 'much advice'", "Not: 'many advices' / 'an advice'", "many + NOUN(pl) | much + NOUN(uncount)"),
    ("articles", "adjective_order", "Multiple adjectives before a noun follow a conventional order: opinion, size, age, shape, colour, origin, material, purpose.", "'a lovely small old round brown Italian wooden table'", "Not: 'a wooden Italian brown round old small lovely table'", "OPINION SIZE AGE SHAPE COLOUR ORIGIN MATERIAL + NOUN"),

    # --- Pronoun case ----------------------------------------------------------
    ("pronouns", "subject_object_case", "Subject pronouns (I, you, he, she, it, we, they) act as the subject; object pronouns (me, you, him, her, it, us, them) act as the object.", "'She gave the book to him.'", "Not: 'Her gave the book to he.'", "PRON(subj) + VERB + PRON(obj)"),
    ("pronouns", "case_in_compounds", "A pronoun keeps its normal case inside a compound subject or object -- test it by dropping the other noun.", "'She and I went.' / 'between you and me'", "Not: 'Her and me went.' / 'between you and I'", "NOUN and PRON(same case as if alone)"),
    ("pronouns", "possessive_pronouns", "Possessive pronouns (mine, yours, his, hers, ours, theirs) show ownership and stand alone; possessive determiners (my, your, his, her, our, their) precede a noun.", "'This book is mine.' vs 'This is my book.'", "Not: 'This book is my.' / 'This is mine book.'", "PRON(poss) alone | DET(poss) + NOUN"),
    ("pronouns", "reflexive_pronouns", "Reflexive pronouns (myself, yourself, himself...) are used when the subject and object refer to the same entity.", "'She taught herself to code.'", "Not: 'She taught her to code.' (meaning herself)", "SUBJ + VERB + PRON(-self, same referent)"),
    ("pronouns", "who_vs_whom", "'Who' is the subject form; 'whom' is the object form, and is what follows a preposition.", "'Who called?' / 'To whom did you speak?'", "Not: 'Whom called?'", "who + VERB | ADP + whom"),

    # --- Common confusions -------------------------------------------------------
    ("common_confusions", "its_vs_its_apostrophe", "'Its' is possessive; \"it's\" is a contraction of 'it is' or 'it has'.", "'The dog wagged its tail.' / \"It's raining.\"", "Not: 'The dog wagged it's tail.'", "its + NOUN | it's = it is/has"),
    ("common_confusions", "there_their_theyre", "'There' indicates place/existence; 'their' is possessive; \"they're\" is a contraction of 'they are'.", "\"They're going to their house over there.\"", "Not: \"Their going to they're house.\"", "there (place) | their + NOUN | they're = they are"),
    ("common_confusions", "your_vs_youre", "'Your' is possessive; \"you're\" is a contraction of 'you are'.", "\"You're wearing your jacket.\"", "Not: \"Your wearing you're jacket.\"", "your + NOUN | you're = you are"),
    ("common_confusions", "whose_vs_whos", "'Whose' is possessive; \"who's\" is a contraction of 'who is' or 'who has'.", "\"Whose coat is this? Who's coming?\"", "Not: \"Who's coat is this?\"", "whose + NOUN | who's = who is/has"),
    ("common_confusions", "affect_vs_effect", "'Affect' is usually a verb (to influence); 'effect' is usually a noun (a result).", "'The rain will affect the game.' / 'The effect was noticeable.'", "Not: 'The rain will effect the game.'", "VERB: affect | NOUN: effect"),
    ("common_confusions", "fewer_vs_less", "'Fewer' is used with countable nouns; 'less' is used with uncountable nouns.", "'Fewer apples, less water.'", "Not: 'Less apples.'", "fewer + NOUN(pl) | less + NOUN(uncount)"),
    ("common_confusions", "then_vs_than", "'Then' refers to time or sequence; 'than' introduces a comparison.", "'She is taller than me, and then she left.'", "Not: 'She is taller then me.'", "COMPARATIVE + than | time: then"),
    ("common_confusions", "lie_vs_lay", "'Lie' (lie/lay/lain) takes no object; 'lay' (lay/laid/laid) requires one.", "'I lie down.' / 'I lay the book down.'", "Not: 'I lay down on the sofa yesterday to rest.' (meaning present)", "lie (no object) | lay + OBJECT"),
    ("common_confusions", "to_too_two", "'To' is a preposition or infinitive marker; 'too' means also or excessively; 'two' is the number.", "'She went to the shop too, and bought two apples.'", "Not: 'She went too the shop.'", "to (ADP) | too (ADV) | two (NUM)"),

    # --- Comparatives & superlatives ------------------------------------------
    ("comparison", "comparative_adjectives", "Short adjectives add '-er' (or use 'more' for longer ones) to compare two things.", "'faster' / 'more efficient'", "Not: 'more faster' / 'efficienter'", "ADJ+er | more + ADJ"),
    ("comparison", "superlative_adjectives", "Short adjectives add '-est' (or use 'most' for longer ones) to compare three or more things.", "'fastest' / 'most efficient'", "Not: 'most fastest'", "the + ADJ+est | the most + ADJ"),
    ("comparison", "irregular_comparatives", "A few common adjectives compare irregularly and never take -er/-est or more/most.", "'good / better / best', 'bad / worse / worst', 'far / further / furthest'", "Not: 'gooder' / 'more better' / 'baddest'", "good->better->best; bad->worse->worst"),
    ("comparison", "as_as_equality", "Equality is expressed with 'as + adjective + as'.", "'She is as tall as her brother.'", "Not: 'She is as tall than her brother.'", "as + ADJ + as"),

    # --- Voice & mood ------------------------------------------------------------
    ("voice", "active_voice", "The subject performs the action.", "'The chef cooked the meal.'", "", "SUBJ(agent) + VERB + OBJ"),
    ("voice", "passive_voice", "The subject receives the action; formed with a form of 'be' + past participle, often with 'by'.", "'The meal was cooked by the chef.'", "Not: 'The meal was cook by the chef.'", "SUBJ(patient) + BE + PAST PARTICIPLE + [by AGENT]"),
    ("mood", "conditional_zero", "Zero conditional: general truths / facts. If + present simple, present simple.", "'If you heat ice, it melts.'", "Not: 'If you will heat ice, it melts.'", "if + PRESENT, PRESENT"),
    ("mood", "conditional_first", "First conditional: real/likely future situations. If + present simple, will + base verb.", "'If it rains, I will stay home.'", "Not: 'If it will rain, I will stay home.'", "if + PRESENT, will + BASE"),
    ("mood", "conditional_second", "Second conditional: hypothetical/unlikely present or future. If + past simple, would + base verb.", "'If I won the lottery, I would travel.'", "Not: 'If I would win the lottery, I would travel.'", "if + PAST, would + BASE"),
    ("mood", "conditional_third", "Third conditional: hypothetical past (didn't happen). If + past perfect, would have + past participle.", "'If I had studied, I would have passed.'", "Not: 'If I would have studied, I would have passed.'", "if + had + PARTICIPLE, would have + PARTICIPLE"),
    ("mood", "subjunctive_were", "In hypothetical or contrary-to-fact clauses, 'were' is used for all persons.", "'If I were you, I would wait.'", "Not: 'If I was you, I would wait.'", "if + SUBJ + were"),
    ("mood", "reported_speech_backshift", "When reporting past speech, the verb usually shifts one tense back and pronouns/time words adjust.", "'She said she was tired.' (from \"I am tired\")", "Not: 'She said she is tired.' (reporting a past statement)", "said (that) + VERB(one tense back)"),

    # --- Negation -----------------------------------------------------------------
    ("negation", "single_negative", "Standard English uses one negative per clause; two cancel out or read as non-standard.", "'I didn't see anything.'", "Not: \"I didn't see nothing.\"", "AUX + not + ... any-"),
    ("negation", "do_support_in_negation", "Without another auxiliary, negation takes do/does/did + not, and the main verb stays in its base form.", "'He does not know.' / 'They did not go.'", "Not: 'He does not knows.' / 'He not knows.'", "DO + not + BASE VERB"),

    # --- Punctuation ---------------------------------------------------------------
    ("punctuation", "comma_in_lists", "Use commas to separate three or more items in a list.", "'I bought apples, oranges, and pears.'", "Not: 'I bought apples oranges and pears.'", "A, B, and C"),
    ("punctuation", "oxford_comma", "The comma before the final conjunction in a list (style choice, but reduces ambiguity).", "'I thanked my parents, Beyoncé, and God.'", "Ambiguous without it: 'I thanked my parents, Beyoncé and God.'", "A, B, and C"),
    ("punctuation", "comma_after_introductory_phrase", "A comma follows an introductory clause or phrase before the main clause.", "'After the meeting, we went home.'", "Not: 'After the meeting we went home.' (in careful prose)", "INTRO PHRASE , MAIN CLAUSE"),
    ("punctuation", "apostrophes_possession", "Add 's to singular nouns, and an apostrophe alone to plural nouns ending in s, to show possession.", "'the cat's toy' / 'the cats' toys'", "Not: 'the cats toy' / 'the cat's toys' (for several cats)", "NOUN's | NOUNs'"),
    ("punctuation", "no_apostrophe_in_plurals", "Plurals never take an apostrophe. It marks possession or omission, not number.", "'The 1990s were quiet. The DVDs arrived.'", "Not: \"The 1990's were quiet. The DVD's arrived.\"", "NOUN + s (no apostrophe)"),
    ("punctuation", "semicolon_join", "A semicolon can join two closely related independent clauses without a conjunction.", "\"I have a test tomorrow; I can't go out tonight.\"", "Not: 'I have a test tomorrow; because I studied.'", "CLAUSE ; CLAUSE"),
    ("punctuation", "colon_intro", "A colon introduces a list, explanation, or elaboration after a complete independent clause.", "'She had one goal: to win.'", "Not: 'The colours are: red, blue and green.'", "INDEPENDENT CLAUSE : LIST/EXPLANATION"),
    ("punctuation", "quotation_marks", "Direct speech goes inside quotation marks, introduced by a comma, with the first word capitalised.", "'She said, \"We are ready.\"'", "Not: 'She said \"we are ready\".'", "VERB(say) , \"Quoted sentence.\""),
    ("punctuation", "capitalization", "Capitalize the first word of a sentence, proper nouns, and the pronoun 'I'.", "'I visited Paris in June.'", "Not: 'i visited paris in june.'", "SENTENCE-INITIAL + PROPN + I"),
    ("punctuation", "end_punctuation", "Every sentence ends with a full stop, question mark, or exclamation mark.", "'It is raining. Is it raining? How it rains!'", "Not: 'It is raining'", "SENTENCE + . | ? | !"),
    ("punctuation", "hyphen_compound_modifier", "Hyphenate a compound modifier before the noun it modifies, but not after.", "'a well-known writer' / 'the writer is well known'", "Not: 'a well known writer'", "ADJ-ADJ + NOUN"),

    # --- Spelling patterns ------------------------------------------------------
    ("spelling", "plural_s_es", "Most nouns add -s; nouns ending in s, x, z, ch, sh add -es.", "'cats', 'boxes', 'wishes'", "Not: 'boxs' / 'wishs'", "NOUN + s | NOUN(s,x,z,ch,sh) + es"),
    ("spelling", "plural_y_to_ies", "A noun ending in consonant + y changes y to -ies; vowel + y just adds -s.", "'baby -> babies' but 'day -> days'", "Not: 'babys' / 'daies'", "C+y -> ies | V+y -> ys"),
    ("spelling", "irregular_plurals", "Some nouns form plurals by vowel change or an old ending, and a few do not change at all.", "'child -> children', 'foot -> feet', 'sheep -> sheep'", "Not: 'childs' / 'foots' / 'sheeps'", "irregular"),
    ("spelling", "third_person_s", "In the present simple, third-person singular verbs add -s (or -es after s, x, z, ch, sh, o).", "'he walks', 'she watches', 'it goes'", "Not: 'he walk' / 'she watchs'", "VERB + s/es (3sg present)"),
    ("spelling", "doubling_before_suffix", "A short stressed syllable ending in a single consonant doubles it before a suffix beginning with a vowel.", "'run -> running', 'stop -> stopped', 'big -> bigger'", "Not: 'runing' / 'stoped'", "CVC + doubled C + -ing/-ed/-er"),
    ("spelling", "drop_e_before_vowel_suffix", "A silent final -e is dropped before a suffix that starts with a vowel, and kept before one that starts with a consonant.", "'make -> making', 'hope -> hoping', but 'care -> careful'", "Not: 'makeing' / 'carful'", "VERB(-e) + -ing/-ed -> drop e"),
]
