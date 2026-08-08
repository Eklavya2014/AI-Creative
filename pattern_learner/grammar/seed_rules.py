"""
Curated foundational English grammar knowledge -- what the system knows
before it reads a single document.

This is deliberately structured rather than a flat list of prose tips,
because downstream code actually *uses* the structure:

  - `incorrect` examples let the system learn by contrast. A rule stated
    only positively ("subjects and verbs agree") is far less useful to a
    checker than one that also carries "The dogs barks" as a known-bad
    form. Several checks in grammar/checker.py are driven directly by
    these counter-examples.
  - `tier` orders knowledge from foundational to advanced, so the system
    can be asked what it knows at a given level, and so a curriculum can
    be built later without re-authoring anything.
  - `pattern` gives a POS-level signature where one exists, which lets a
    rule be matched against spaCy's tagging of real ingested text --
    connecting curated knowledge to the statistics learned from documents.
  - `related` cross-links rules into a graph, so explaining one rule can
    pull in the rules it depends on or is commonly confused with.
  - `exceptions` are recorded explicitly, because English grammar rules
    without their exceptions are quietly wrong most of the time, and a
    system that states them as absolutes will confidently mislead.

Alongside the rules are reference tables (irregular verbs, irregular
plurals, modal meanings, confusable-word tests). Those are lookup data,
not prose -- the checker consults them directly rather than hoping a
statistical model has memorized them.

POS tags in `pattern` use spaCy's coarse Universal POS tagset (DET, NOUN,
VERB, AUX, ADJ, ADV, ADP, PRON, PROPN, NUM, CCONJ, SCONJ, PART, PUNCT)
so patterns can be matched against the parsed output in grammar/extractor.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Difficulty tiers -----------------------------------------------------------
TIER_FOUNDATIONAL = 1   # needed to form any correct sentence at all
TIER_INTERMEDIATE = 2   # needed to write fluent, varied, correct prose
TIER_ADVANCED = 3       # needed to write precise, stylistically controlled prose


@dataclass(frozen=True)
class GrammarRule:
    """One unit of grammar knowledge.

    `rule_id` is a stable dotted slug (e.g. "agreement.subject_verb.basic").
    It is the primary key in the database and the target of `related`
    links, so it must not change once written -- rename the `name` field
    instead if wording needs to improve.
    """
    rule_id: str
    category: str
    name: str
    tier: int
    explanation: str
    correct: tuple[str, ...] = ()
    incorrect: tuple[str, ...] = ()
    pattern: str | None = None
    exceptions: tuple[str, ...] = ()
    related: tuple[str, ...] = ()


# ===========================================================================
# TIER 1 -- FOUNDATIONAL
# ===========================================================================

_PARTS_OF_SPEECH = [
    GrammarRule(
        rule_id="pos.noun",
        category="parts_of_speech",
        name="Noun",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A noun names a person, place, thing, idea, or quality. Nouns can be "
            "common (city) or proper (Paris), concrete (stone) or abstract (justice), "
            "countable (three books) or uncountable (water, advice)."
        ),
        correct=("The city was loud.", "Justice requires patience.", "She poured water."),
        incorrect=("She gave me an advice.",),
        pattern="NOUN",
        exceptions=(
            "Uncountable nouns (advice, information, furniture, luggage) take no "
            "plural -s and no 'a/an': 'a piece of advice', not 'an advice'.",
        ),
        related=("pos.determiner", "number.countable_uncountable"),
    ),
    GrammarRule(
        rule_id="pos.pronoun",
        category="parts_of_speech",
        name="Pronoun",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A pronoun stands in for a noun already known from context. The noun it "
            "replaces is its antecedent."
        ),
        correct=("Maya arrived early because she wanted a seat.",),
        incorrect=("Maya arrived early because Maya wanted a seat.",),
        pattern="PRON",
        related=("pronouns.case", "agreement.pronoun_antecedent"),
    ),
    GrammarRule(
        rule_id="pos.verb",
        category="parts_of_speech",
        name="Verb",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A verb expresses an action (run), an occurrence (happen), or a state of "
            "being (be, seem). Every independent clause needs at least one finite verb."
        ),
        correct=("They run every morning.", "The problem seems difficult."),
        incorrect=("They every morning.",),
        pattern="VERB",
        related=("sentence.independent_clause", "verbs.finite_vs_nonfinite"),
    ),
    GrammarRule(
        rule_id="pos.auxiliary",
        category="parts_of_speech",
        name="Auxiliary (helping) verb",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Auxiliaries (be, have, do) and modals (can, will, must) combine with a "
            "main verb to build tense, aspect, voice, mood, questions, and negation."
        ),
        correct=("She has finished.", "Do you know?", "It was written by hand."),
        incorrect=("She have finished.", "You know not the answer."),
        pattern="AUX VERB",
        related=("tense.present_perfect", "voice.passive", "modals.overview"),
    ),
    GrammarRule(
        rule_id="pos.adjective",
        category="parts_of_speech",
        name="Adjective",
        tier=TIER_FOUNDATIONAL,
        explanation="An adjective modifies a noun or pronoun, describing or limiting it.",
        correct=("The quiet room calmed her.", "The room was quiet."),
        incorrect=("The quietly room calmed her.",),
        pattern="ADJ NOUN",
        related=("pos.adverb", "adjectives.order", "comparison.comparative"),
    ),
    GrammarRule(
        rule_id="pos.adverb",
        category="parts_of_speech",
        name="Adverb",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "An adverb modifies a verb, adjective, or another adverb, answering how, "
            "when, where, how often, or to what degree."
        ),
        correct=("She spoke quietly.", "The test was surprisingly easy."),
        incorrect=("She spoke quiet.",),
        pattern="VERB ADV",
        exceptions=(
            "Linking verbs (be, seem, feel, taste, look) take an adjective, not an "
            "adverb: 'The soup tastes good', not 'tastes well' (unless describing "
            "the ability to taste).",
        ),
        related=("pos.adjective", "verbs.linking"),
    ),
    GrammarRule(
        rule_id="pos.preposition",
        category="parts_of_speech",
        name="Preposition",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A preposition relates a noun or pronoun to another word, usually "
            "expressing place, time, direction, or manner. It takes an object, "
            "forming a prepositional phrase."
        ),
        correct=("The book is on the table.", "We left after the storm."),
        incorrect=("The book is on.",),
        pattern="ADP DET NOUN",
        related=("prepositions.time", "prepositions.place"),
    ),
    GrammarRule(
        rule_id="pos.conjunction",
        category="parts_of_speech",
        name="Conjunction",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A conjunction joins words, phrases, or clauses. Coordinating conjunctions "
            "(for, and, nor, but, or, yet, so -- FANBOYS) join equals; subordinating "
            "conjunctions (because, although, when, if) attach a dependent clause."
        ),
        correct=("Bread and butter.", "We stayed because it rained."),
        incorrect=("We stayed, it rained.",),
        pattern="CCONJ",
        related=("sentence.compound", "sentence.complex", "punctuation.comma_splice"),
    ),
    GrammarRule(
        rule_id="pos.determiner",
        category="parts_of_speech",
        name="Determiner",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A determiner introduces a noun and signals definiteness, quantity, or "
            "possession: articles (a, an, the), demonstratives (this, those), "
            "possessives (my, their), and quantifiers (some, many, each)."
        ),
        correct=("The dog chased a ball.", "Each student brought their laptop."),
        incorrect=("Dog chased ball.",),
        pattern="DET NOUN",
        related=("articles.definite_indefinite", "articles.a_vs_an"),
    ),
    GrammarRule(
        rule_id="pos.interjection",
        category="parts_of_speech",
        name="Interjection",
        tier=TIER_FOUNDATIONAL,
        explanation="An interjection expresses sudden emotion and is grammatically independent.",
        correct=("Wow, that was fast.",),
        related=(),
    ),
]

_SENTENCE_STRUCTURE = [
    GrammarRule(
        rule_id="sentence.word_order",
        category="sentence_structure",
        name="Basic word order (SVO)",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "English declarative clauses follow Subject-Verb-Object order. Unlike "
            "heavily inflected languages, English relies on word order to signal who "
            "does what, so changing the order changes the meaning."
        ),
        correct=("She reads books.", "The dog bit the man."),
        incorrect=("Books she reads.",),
        pattern="NOUN VERB NOUN",
        exceptions=(
            "Questions invert subject and auxiliary ('Is she reading?'), and some "
            "constructions front elements for emphasis ('Never had I seen it').",
        ),
        related=("questions.inversion", "syntax.inversion"),
    ),
    GrammarRule(
        rule_id="sentence.independent_clause",
        category="sentence_structure",
        name="Independent clause",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "An independent clause contains a subject and a finite verb and expresses "
            "a complete thought, so it can stand alone as a sentence."
        ),
        correct=("The rain stopped.",),
        incorrect=("Because the rain stopped.",),
        related=("sentence.dependent_clause", "sentence.fragment"),
    ),
    GrammarRule(
        rule_id="sentence.dependent_clause",
        category="sentence_structure",
        name="Dependent (subordinate) clause",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A dependent clause has a subject and verb but begins with a subordinating "
            "word, so it cannot stand alone and must attach to an independent clause."
        ),
        correct=("Because the rain stopped, we went outside.",),
        incorrect=("Because the rain stopped.",),
        pattern="SCONJ NOUN VERB",
        related=("sentence.independent_clause", "sentence.complex", "sentence.fragment"),
    ),
    GrammarRule(
        rule_id="sentence.fragment",
        category="sentence_structure",
        name="Sentence fragment (error)",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A fragment is punctuated as a sentence but lacks a subject, a finite verb, "
            "or independence. Fix it by supplying the missing element or joining it to "
            "a neighbouring clause."
        ),
        correct=("Running through the park, she felt free.",),
        incorrect=("Running through the park.", "Which was surprising."),
        related=("sentence.independent_clause",),
    ),
    GrammarRule(
        rule_id="sentence.compound",
        category="sentence_structure",
        name="Compound sentence",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Two or more independent clauses joined by a coordinating conjunction with "
            "a comma, or by a semicolon."
        ),
        correct=("I wanted to go, but it was raining.", "I wanted to go; it was raining."),
        incorrect=("I wanted to go but it was raining and I stayed home and read.",),
        related=("pos.conjunction", "punctuation.comma_splice", "punctuation.semicolon"),
    ),
    GrammarRule(
        rule_id="sentence.complex",
        category="sentence_structure",
        name="Complex sentence",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "One independent clause plus at least one dependent clause. When the "
            "dependent clause comes first, it is followed by a comma."
        ),
        correct=("Although it was raining, I went for a walk.", "I went for a walk although it was raining."),
        related=("sentence.dependent_clause", "punctuation.comma_introductory"),
    ),
    GrammarRule(
        rule_id="sentence.run_on",
        category="sentence_structure",
        name="Run-on sentence (error)",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Two independent clauses joined with no punctuation or conjunction. Fix "
            "with a period, semicolon, or comma-plus-conjunction."
        ),
        correct=("I like tea; I drink it daily.", "I like tea, and I drink it daily."),
        incorrect=("I like tea I drink it daily.",),
        related=("punctuation.comma_splice", "sentence.compound"),
    ),
]

_AGREEMENT = [
    GrammarRule(
        rule_id="agreement.subject_verb.basic",
        category="agreement",
        name="Subject-verb agreement",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A finite verb agrees in number with its subject: a singular subject takes "
            "a singular verb, a plural subject a plural verb. In the present tense this "
            "usually means a third-person singular subject takes a verb ending in -s."
        ),
        correct=("The dog barks.", "The dogs bark.", "She writes daily."),
        incorrect=("The dog bark.", "The dogs barks.", "She write daily."),
        pattern="NOUN VERB",
        related=("agreement.intervening_phrase", "agreement.compound_and", "agreement.collective"),
    ),
    GrammarRule(
        rule_id="agreement.intervening_phrase",
        category="agreement",
        name="Agreement across an intervening phrase",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "The verb agrees with the grammatical subject, not with a nearer noun "
            "inside an intervening prepositional phrase. This is one of the most "
            "common real-world agreement errors."
        ),
        correct=("The box of old books is heavy.", "The list of names was long."),
        incorrect=("The box of old books are heavy.", "The list of names were long."),
        related=("agreement.subject_verb.basic",),
    ),
    GrammarRule(
        rule_id="agreement.compound_and",
        category="agreement",
        name="Compound subjects with 'and'",
        tier=TIER_INTERMEDIATE,
        explanation="Subjects joined by 'and' normally take a plural verb.",
        correct=("Tom and Jerry are friends.",),
        incorrect=("Tom and Jerry is friends.",),
        exceptions=(
            "A compound naming a single entity or idea takes a singular verb: "
            "'Fish and chips is my favourite meal.'",
        ),
        related=("agreement.subject_verb.basic", "agreement.compound_or"),
    ),
    GrammarRule(
        rule_id="agreement.compound_or",
        category="agreement",
        name="Compound subjects with 'or'/'nor'",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "With subjects joined by 'or' or 'nor', the verb agrees with the nearer "
            "subject (the proximity rule)."
        ),
        correct=("Neither the dogs nor the cat is hungry.", "Neither the cat nor the dogs are hungry."),
        incorrect=("Neither the dogs nor the cat are hungry.",),
        related=("agreement.compound_and",),
    ),
    GrammarRule(
        rule_id="agreement.collective",
        category="agreement",
        name="Collective nouns",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Collective nouns (team, family, committee, government) take a singular "
            "verb in American English when the group acts as one unit."
        ),
        correct=("The team wins often.", "The committee has decided."),
        exceptions=(
            "British English commonly treats collectives as plural when emphasising "
            "the individuals: 'The team are arguing among themselves.'",
        ),
        related=("agreement.subject_verb.basic",),
    ),
    GrammarRule(
        rule_id="agreement.indefinite_pronouns",
        category="agreement",
        name="Indefinite pronoun agreement",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Indefinite pronouns ending in -one, -body, -thing (everyone, nobody, "
            "something), plus each and either, are grammatically singular and take a "
            "singular verb."
        ),
        correct=("Everyone is ready.", "Each of the students has a locker."),
        incorrect=("Everyone are ready.", "Each of the students have a locker."),
        exceptions=(
            "Some, any, all, most, and none take their number from the noun they "
            "refer to: 'Some of the water is gone' but 'Some of the books are gone.'",
        ),
        related=("agreement.subject_verb.basic", "agreement.pronoun_antecedent"),
    ),
    GrammarRule(
        rule_id="agreement.pronoun_antecedent",
        category="agreement",
        name="Pronoun-antecedent agreement",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A pronoun agrees with its antecedent in number and person. Singular "
            "'they' is standard and accepted for a person of unknown or unspecified "
            "gender, and increasingly as a personal pronoun."
        ),
        correct=("Each student must bring their laptop.", "The engineers submitted their reports."),
        incorrect=("The engineers submitted his report.",),
        related=("pos.pronoun", "agreement.indefinite_pronouns"),
    ),
    GrammarRule(
        rule_id="agreement.there_is_are",
        category="agreement",
        name="'There is' vs 'there are'",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "In existential 'there' sentences the verb agrees with the noun that "
            "follows it, since 'there' is a placeholder, not the real subject."
        ),
        correct=("There is one reason.", "There are three reasons."),
        incorrect=("There is three reasons.",),
        related=("agreement.subject_verb.basic",),
    ),
]

_ARTICLES = [
    GrammarRule(
        rule_id="articles.a_vs_an",
        category="articles",
        name="'A' vs 'an'",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Use 'a' before a consonant SOUND and 'an' before a vowel SOUND. This is "
            "governed by pronunciation, not spelling, which is why 'a university' "
            "(starts with a /j/ sound) and 'an hour' (silent h) both look wrong but "
            "are correct."
        ),
        correct=("a university", "an hour", "an honest answer", "a European city", "an MRI scan"),
        incorrect=("an university", "a hour", "a honest answer"),
        pattern="DET NOUN",
        related=("articles.definite_indefinite", "pos.determiner"),
    ),
    GrammarRule(
        rule_id="articles.definite_indefinite",
        category="articles",
        name="Definite vs indefinite article",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "'A/an' introduces a noun not yet known to the reader; 'the' marks a noun "
            "as specific or already identified. First mention typically takes 'a', "
            "subsequent mentions 'the'."
        ),
        correct=("I saw a cat. The cat was black.",),
        incorrect=("I saw the cat. A cat was black.",),
        related=("articles.a_vs_an", "articles.zero_article"),
    ),
    GrammarRule(
        rule_id="articles.zero_article",
        category="articles",
        name="Zero article",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Plural and uncountable nouns used in a general sense take no article at "
            "all. Adding 'the' narrows them to a specific set."
        ),
        correct=("Water freezes at zero degrees.", "Dogs are loyal.", "The water in this glass is cold."),
        incorrect=("The water freezes at zero degrees.",),
        related=("articles.definite_indefinite", "number.countable_uncountable"),
    ),
]

# ===========================================================================
# TIER 2 -- INTERMEDIATE
# ===========================================================================

_PREPOSITIONS = [
    GrammarRule(
        rule_id="prepositions.time",
        category="prepositions",
        name="Prepositions of time (in, on, at)",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Use 'at' for clock times, 'on' for days and dates, and 'in' for longer "
            "periods such as months, seasons, years, and centuries."
        ),
        correct=("at 3 p.m.", "on Monday", "on 5 June", "in July", "in 1947", "in the morning"),
        incorrect=("in Monday", "at July", "on the morning"),
        pattern="ADP NOUN",
        exceptions=("'At night' breaks the pattern, as do 'at the weekend' (British) and 'on the weekend' (American).",),
        related=("pos.preposition", "prepositions.place"),
    ),
    GrammarRule(
        rule_id="prepositions.place",
        category="prepositions",
        name="Prepositions of place (in, on, at)",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Use 'in' for enclosed spaces and areas, 'on' for surfaces and lines, and "
            "'at' for specific points or addresses."
        ),
        correct=("in the room", "in India", "on the table", "on the wall", "at the door", "at 42 Nehru Road"),
        incorrect=("on the room", "in the table"),
        pattern="ADP DET NOUN",
        related=("pos.preposition", "prepositions.time"),
    ),
    GrammarRule(
        rule_id="prepositions.stranding",
        category="prepositions",
        name="Ending a sentence with a preposition",
        tier=TIER_ADVANCED,
        explanation=(
            "Preposition stranding is grammatical in English and always has been. The "
            "supposed prohibition was imported from Latin and is not a rule of English, "
            "though fronting the preposition can suit formal registers."
        ),
        correct=("What are you looking at?", "At what are you looking?"),
        related=("pos.preposition", "pronouns.who_whom"),
    ),
]

_TENSE = [
    GrammarRule(
        rule_id="tense.simple_present",
        category="tense",
        name="Simple present",
        tier=TIER_FOUNDATIONAL,
        explanation="Habits, repeated actions, general truths, and fixed schedules.",
        correct=("She walks to work.", "Water boils at 100 degrees Celsius."),
        incorrect=("She walk to work.",),
        pattern="NOUN VERB",
        related=("agreement.subject_verb.basic", "tense.present_continuous"),
    ),
    GrammarRule(
        rule_id="tense.present_continuous",
        category="tense",
        name="Present continuous (progressive)",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Actions in progress now or temporary ongoing situations. Formed with "
            "am/is/are + present participle (-ing)."
        ),
        correct=("She is walking to work.", "I am living in Delhi this year."),
        incorrect=("She is walk to work.",),
        pattern="AUX VERB",
        exceptions=(
            "Stative verbs (know, believe, own, contain, seem) normally avoid the "
            "continuous: 'I know the answer', not 'I am knowing the answer.'",
        ),
        related=("tense.simple_present", "verbs.stative"),
    ),
    GrammarRule(
        rule_id="tense.present_perfect",
        category="tense",
        name="Present perfect",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "An action completed at an unspecified past time, or continuing to now, "
            "with present relevance. Formed with has/have + past participle. It is "
            "incompatible with a finished specific time expression."
        ),
        correct=("She has walked to work.", "I have lived here since 2019."),
        incorrect=("I have seen him yesterday.",),
        pattern="AUX VERB",
        related=("tense.simple_past", "tense.present_perfect_continuous"),
    ),
    GrammarRule(
        rule_id="tense.present_perfect_continuous",
        category="tense",
        name="Present perfect continuous",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "An action that started in the past and continues, emphasising duration. "
            "Formed with has/have been + present participle."
        ),
        correct=("She has been walking for an hour.",),
        related=("tense.present_perfect",),
    ),
    GrammarRule(
        rule_id="tense.simple_past",
        category="tense",
        name="Simple past",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A completed action at a specific past time. Regular verbs add -ed; "
            "irregular verbs use their own past form."
        ),
        correct=("She walked to work.", "He wrote the letter yesterday."),
        incorrect=("He writed the letter yesterday.",),
        related=("tense.present_perfect", "verbs.irregular"),
    ),
    GrammarRule(
        rule_id="tense.past_continuous",
        category="tense",
        name="Past continuous",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "An action in progress at a past moment, often interrupted by another. "
            "Formed with was/were + present participle."
        ),
        correct=("She was walking to work when it started to rain.",),
        incorrect=("She was walk to work when it rained.",),
        related=("tense.simple_past",),
    ),
    GrammarRule(
        rule_id="tense.past_perfect",
        category="tense",
        name="Past perfect",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "An action completed before another past action, making the sequence "
            "explicit. Formed with had + past participle."
        ),
        correct=("She had walked to work before it rained.",),
        incorrect=("She had walk to work before it rained.",),
        related=("tense.simple_past", "tense.past_perfect_continuous"),
    ),
    GrammarRule(
        rule_id="tense.past_perfect_continuous",
        category="tense",
        name="Past perfect continuous",
        tier=TIER_ADVANCED,
        explanation="A continuing action in progress before another past point.",
        correct=("She had been walking for an hour when it rained.",),
        related=("tense.past_perfect",),
    ),
    GrammarRule(
        rule_id="tense.simple_future",
        category="tense",
        name="Simple future",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "A future action, formed with will + base verb, or with 'be going to' for "
            "intentions and predictions based on present evidence."
        ),
        correct=("She will walk to work.", "It is going to rain."),
        incorrect=("She will walks to work.", "She will to walk to work."),
        related=("tense.future_continuous", "modals.overview"),
    ),
    GrammarRule(
        rule_id="tense.future_continuous",
        category="tense",
        name="Future continuous",
        tier=TIER_INTERMEDIATE,
        explanation="An action that will be in progress at a specific future time.",
        correct=("She will be walking to work at 8 a.m.",),
        related=("tense.simple_future",),
    ),
    GrammarRule(
        rule_id="tense.future_perfect",
        category="tense",
        name="Future perfect",
        tier=TIER_ADVANCED,
        explanation="An action that will be completed before a stated future point.",
        correct=("She will have walked to work by 9 a.m.",),
        related=("tense.simple_future",),
    ),
    GrammarRule(
        rule_id="tense.future_perfect_continuous",
        category="tense",
        name="Future perfect continuous",
        tier=TIER_ADVANCED,
        explanation="A continuing action up to a future point, emphasising duration.",
        correct=("By 9 a.m. she will have been walking for an hour.",),
        related=("tense.future_perfect",),
    ),
    GrammarRule(
        rule_id="tense.sequence",
        category="tense",
        name="Sequence of tenses (backshift)",
        tier=TIER_ADVANCED,
        explanation=(
            "In reported speech, the verb usually shifts one step into the past when "
            "the reporting verb is past: present becomes past, past becomes past perfect."
        ),
        correct=('She said she was tired.', 'He said he had finished.'),
        incorrect=('She said she is tired.',),
        exceptions=(
            "No backshift is needed for statements still true at the time of "
            "reporting: 'He said the Earth orbits the Sun.'",
        ),
        related=("tense.past_perfect",),
    ),
]

_VERBS = [
    GrammarRule(
        rule_id="verbs.finite_vs_nonfinite",
        category="verbs",
        name="Finite vs non-finite verbs",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "A finite verb carries tense and agrees with a subject; non-finite forms "
            "(infinitive, gerund, participle) do not and cannot head a clause alone."
        ),
        correct=("She wants to leave.", "Running is healthy."),
        incorrect=("She to leave.",),
        related=("pos.verb", "verbs.gerund_vs_infinitive"),
    ),
    GrammarRule(
        rule_id="verbs.transitive_intransitive",
        category="verbs",
        name="Transitive vs intransitive verbs",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "A transitive verb takes a direct object; an intransitive verb does not. "
            "Some verbs can be either, with different meanings."
        ),
        correct=("She raised the flag.", "The sun rose.", "He runs a company.", "He runs fast."),
        incorrect=("The sun raised.", "She rose the flag."),
        related=("voice.passive",),
    ),
    GrammarRule(
        rule_id="verbs.linking",
        category="verbs",
        name="Linking verbs take adjectives",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Linking verbs (be, seem, become, feel, look, taste, smell, sound) connect "
            "the subject to a description, so they take a predicate adjective, not an "
            "adverb."
        ),
        correct=("The soup tastes good.", "She feels bad about it."),
        incorrect=("The soup tastes well.", "She feels badly about it."),
        related=("pos.adverb", "pos.adjective"),
    ),
    GrammarRule(
        rule_id="verbs.stative",
        category="verbs",
        name="Stative verbs",
        tier=TIER_ADVANCED,
        explanation=(
            "Verbs of state -- knowledge (know, believe), possession (own, belong), "
            "senses (see, hear), and emotion (love, hate) -- normally resist the "
            "continuous aspect."
        ),
        correct=("I know the answer.", "This belongs to her."),
        incorrect=("I am knowing the answer.",),
        exceptions=(
            "Some stative verbs take the continuous with a shifted, dynamic meaning: "
            "'I'm thinking about it' (mental activity) vs 'I think so' (opinion).",
        ),
        related=("tense.present_continuous",),
    ),
    GrammarRule(
        rule_id="verbs.irregular",
        category="verbs",
        name="Irregular verb forms",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Irregular verbs do not form the past and past participle with -ed. Their "
            "three principal parts must be memorised (see IRREGULAR_VERBS)."
        ),
        correct=("go / went / gone", "write / wrote / written", "She has gone home."),
        incorrect=("She has went home.", "He writed a letter."),
        related=("tense.simple_past", "tense.present_perfect"),
    ),
    GrammarRule(
        rule_id="verbs.gerund_vs_infinitive",
        category="verbs",
        name="Gerund vs infinitive complements",
        tier=TIER_ADVANCED,
        explanation=(
            "Some verbs take a gerund (enjoy, avoid, finish, suggest), others an "
            "infinitive (want, decide, hope, agree), and a few take either with a "
            "change in meaning."
        ),
        correct=("She enjoys reading.", "She wants to read.", "He stopped smoking.", "He stopped to smoke."),
        incorrect=("She enjoys to read.", "She wants reading."),
        related=("verbs.finite_vs_nonfinite",),
    ),
]

_PRONOUNS = [
    GrammarRule(
        rule_id="pronouns.case",
        category="pronouns",
        name="Subject vs object case",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Subject pronouns (I, he, she, we, they, who) act as subjects; object "
            "pronouns (me, him, her, us, them, whom) act as objects of verbs and "
            "prepositions."
        ),
        correct=("She gave the book to him.", "He and I went.", "between you and me"),
        incorrect=("Her gave the book to he.", "Him and me went.", "between you and I"),
        related=("pos.pronoun", "pronouns.who_whom"),
    ),
    GrammarRule(
        rule_id="pronouns.possessive",
        category="pronouns",
        name="Possessive pronouns vs possessive determiners",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Possessive determiners (my, your, his, her, our, their) precede a noun; "
            "possessive pronouns (mine, yours, his, hers, ours, theirs) stand alone. "
            "Neither takes an apostrophe."
        ),
        correct=("This is my book.", "This book is mine.", "The choice is theirs."),
        incorrect=("This book is mine's.", "The choice is their's."),
        related=("confusions.its_its", "punctuation.apostrophe_possession"),
    ),
    GrammarRule(
        rule_id="pronouns.reflexive",
        category="pronouns",
        name="Reflexive pronouns",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Reflexive pronouns (myself, yourself, himself, herself, ourselves, "
            "themselves) are used when the subject and object are the same, or for "
            "emphasis. They are not substitutes for subject or object pronouns."
        ),
        correct=("She taught herself to code.", "I did it myself."),
        incorrect=("Please contact myself.", "John and myself attended."),
        related=("pronouns.case",),
    ),
    GrammarRule(
        rule_id="pronouns.who_whom",
        category="pronouns",
        name="Who vs whom",
        tier=TIER_ADVANCED,
        explanation=(
            "'Who' is the subject form, 'whom' the object form. Test by substituting "
            "he/him: if 'he' fits, use who; if 'him' fits, use whom."
        ),
        correct=("Who wrote this?", "To whom should I send it?"),
        incorrect=("Whom wrote this?",),
        related=("pronouns.case", "clauses.relative"),
    ),
    GrammarRule(
        rule_id="pronouns.ambiguous_reference",
        category="pronouns",
        name="Ambiguous pronoun reference (error)",
        tier=TIER_ADVANCED,
        explanation=(
            "A pronoun must have exactly one clear antecedent. If two nouns could be "
            "the referent, repeat the noun instead."
        ),
        correct=("When Ravi met Sam, Ravi was nervous.",),
        incorrect=("When Ravi met Sam, he was nervous.",),
        related=("agreement.pronoun_antecedent",),
    ),
]

_COMPARISON = [
    GrammarRule(
        rule_id="comparison.comparative",
        category="comparison",
        name="Comparative forms",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Compare two things with -er (one syllable, and two-syllable adjectives "
            "ending in -y) or 'more' (longer adjectives). Never both at once."
        ),
        correct=("faster", "happier", "more efficient", "She is taller than he is."),
        incorrect=("more faster", "more happier", "efficienter"),
        related=("comparison.superlative", "comparison.irregular"),
    ),
    GrammarRule(
        rule_id="comparison.superlative",
        category="comparison",
        name="Superlative forms",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Compare three or more with -est or 'most', normally preceded by 'the'."
        ),
        correct=("the fastest", "the most efficient"),
        incorrect=("the most fastest", "the efficientest"),
        related=("comparison.comparative",),
    ),
    GrammarRule(
        rule_id="comparison.irregular",
        category="comparison",
        name="Irregular comparison",
        tier=TIER_INTERMEDIATE,
        explanation="Some adjectives and adverbs compare irregularly and must be memorised.",
        correct=("good/better/best", "bad/worse/worst", "far/farther/farthest", "little/less/least"),
        incorrect=("gooder", "baddest", "more better"),
        related=("comparison.comparative",),
    ),
    GrammarRule(
        rule_id="comparison.fewer_less",
        category="comparison",
        name="Fewer vs less",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "'Fewer' modifies countable nouns; 'less' modifies uncountable nouns and "
            "measures treated as a single quantity."
        ),
        correct=("fewer apples", "less water", "less than five miles"),
        incorrect=("less apples", "fewer water"),
        related=("number.countable_uncountable",),
    ),
]

_MODALS = [
    GrammarRule(
        rule_id="modals.overview",
        category="modals",
        name="Modal verbs",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Modals (can, could, may, might, must, shall, should, will, would) express "
            "ability, permission, obligation, or likelihood. They take a bare "
            "infinitive, never change form for person, and never stack."
        ),
        correct=("She can swim.", "You must leave.", "It might rain."),
        incorrect=("She cans swim.", "She can to swim.", "She must can swim."),
        pattern="AUX VERB",
        related=("modals.obligation", "modals.possibility", "pos.auxiliary"),
    ),
    GrammarRule(
        rule_id="modals.obligation",
        category="modals",
        name="Expressing obligation",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "'Must' expresses strong internal obligation, 'have to' external "
            "obligation, and 'should' advice. 'Must not' forbids; 'do not have to' "
            "merely removes the requirement -- these are opposites, not synonyms."
        ),
        correct=("You must not park here.", "You do not have to come."),
        related=("modals.overview",),
    ),
    GrammarRule(
        rule_id="modals.possibility",
        category="modals",
        name="Expressing possibility and deduction",
        tier=TIER_ADVANCED,
        explanation=(
            "'May', 'might', and 'could' express possibility; 'must' expresses "
            "confident deduction; 'can't' expresses confident negative deduction."
        ),
        correct=("She must be tired.", "That can't be right.", "It might snow."),
        related=("modals.overview",),
    ),
    GrammarRule(
        rule_id="modals.perfect",
        category="modals",
        name="Perfect modals",
        tier=TIER_ADVANCED,
        explanation=(
            "Modal + have + past participle refers to the past: unrealised "
            "possibilities, regrets, or deductions about past events. The contraction "
            "sounds like 'of', which is the source of a very common spelling error."
        ),
        correct=("She should have called.", "He must have left already."),
        incorrect=("She should of called.",),
        related=("modals.overview", "confusions.have_of"),
    ),
]

_VOICE_MOOD = [
    GrammarRule(
        rule_id="voice.active",
        category="voice",
        name="Active voice",
        tier=TIER_FOUNDATIONAL,
        explanation="The subject performs the action. Usually clearer and more direct.",
        correct=("The chef cooked the meal.",),
        related=("voice.passive",),
    ),
    GrammarRule(
        rule_id="voice.passive",
        category="voice",
        name="Passive voice",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "The subject receives the action, formed with be + past participle, "
            "optionally naming the agent with 'by'. Appropriate when the agent is "
            "unknown, unimportant, or deliberately de-emphasised."
        ),
        correct=("The meal was cooked by the chef.", "The samples were analysed twice."),
        incorrect=("The meal was cook by the chef.",),
        pattern="AUX VERB ADP",
        related=("voice.active", "verbs.transitive_intransitive"),
    ),
    GrammarRule(
        rule_id="mood.conditional_zero",
        category="mood",
        name="Zero conditional",
        tier=TIER_INTERMEDIATE,
        explanation="General truths and scientific facts: if + present simple, present simple.",
        correct=("If you heat ice, it melts.",),
        related=("mood.conditional_first",),
    ),
    GrammarRule(
        rule_id="mood.conditional_first",
        category="mood",
        name="First conditional",
        tier=TIER_INTERMEDIATE,
        explanation="Real and likely future situations: if + present simple, will + base verb.",
        correct=("If it rains, I will stay home.",),
        incorrect=("If it will rain, I will stay home.",),
        related=("mood.conditional_second",),
    ),
    GrammarRule(
        rule_id="mood.conditional_second",
        category="mood",
        name="Second conditional",
        tier=TIER_ADVANCED,
        explanation=(
            "Hypothetical or unlikely present/future: if + past simple, would + base "
            "verb. Formal usage prefers 'were' for all persons."
        ),
        correct=("If I won the lottery, I would travel.", "If I were you, I would wait."),
        incorrect=("If I would win the lottery, I would travel.",),
        related=("mood.subjunctive", "mood.conditional_third"),
    ),
    GrammarRule(
        rule_id="mood.conditional_third",
        category="mood",
        name="Third conditional",
        tier=TIER_ADVANCED,
        explanation=(
            "Hypothetical past that did not happen: if + past perfect, would have + "
            "past participle."
        ),
        correct=("If I had studied, I would have passed.",),
        incorrect=("If I would have studied, I would have passed.",),
        related=("mood.conditional_second", "tense.past_perfect"),
    ),
    GrammarRule(
        rule_id="mood.subjunctive",
        category="mood",
        name="Subjunctive mood",
        tier=TIER_ADVANCED,
        explanation=(
            "The subjunctive expresses wishes, demands, suggestions, and "
            "counterfactuals. It uses the bare base form after verbs like demand, "
            "suggest, insist, and 'were' for counterfactual 'be'."
        ),
        correct=("I suggest that he go now.", "She demanded that it be finished.", "I wish I were taller."),
        incorrect=("I suggest that he goes now.", "I wish I was taller."),
        related=("mood.conditional_second",),
    ),
    GrammarRule(
        rule_id="mood.imperative",
        category="mood",
        name="Imperative mood",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Commands and requests use the bare base verb with an implied subject "
            "'you'."
        ),
        correct=("Close the door.", "Please sit down."),
        related=("sentence.independent_clause",),
    ),
]

_CLAUSES = [
    GrammarRule(
        rule_id="clauses.relative",
        category="clauses",
        name="Relative clauses",
        tier=TIER_ADVANCED,
        explanation=(
            "Relative clauses modify a noun using who, whom, whose, which, or that. "
            "Use who for people, which for things, and that for either in restrictive "
            "clauses."
        ),
        correct=("The engineer who designed it left.", "The bridge that collapsed was old."),
        incorrect=("The engineer which designed it left.",),
        related=("clauses.restrictive_nonrestrictive", "pronouns.who_whom"),
    ),
    GrammarRule(
        rule_id="clauses.restrictive_nonrestrictive",
        category="clauses",
        name="Restrictive vs non-restrictive clauses",
        tier=TIER_ADVANCED,
        explanation=(
            "A restrictive clause identifies which one and takes no commas. A "
            "non-restrictive clause adds optional detail and is set off by commas. "
            "The comma changes the meaning, not just the punctuation."
        ),
        correct=(
            "The students who studied passed.",
            "My brother, who lives in Pune, called.",
        ),
        incorrect=("My brother who lives in Pune called, and my other brother did too.",),
        related=("clauses.relative", "punctuation.comma_nonrestrictive"),
    ),
    GrammarRule(
        rule_id="clauses.participial_phrase",
        category="clauses",
        name="Participial phrases",
        tier=TIER_ADVANCED,
        explanation=(
            "A participial phrase modifies a noun using a present (-ing) or past "
            "(-ed) participle. It must sit next to the noun it modifies."
        ),
        correct=("Exhausted by the climb, she rested.",),
        incorrect=("Exhausted by the climb, the summit still seemed distant.",),
        related=("modifiers.dangling",),
    ),
]

_MODIFIERS = [
    GrammarRule(
        rule_id="modifiers.dangling",
        category="modifiers",
        name="Dangling modifier (error)",
        tier=TIER_ADVANCED,
        explanation=(
            "A modifying phrase must have a subject in the sentence to attach to. If "
            "the thing it describes is missing, the modifier dangles and produces an "
            "unintended meaning."
        ),
        correct=("Walking to school, I saw a hawk.",),
        incorrect=("Walking to school, the hawk was visible.",),
        related=("modifiers.misplaced", "clauses.participial_phrase"),
    ),
    GrammarRule(
        rule_id="modifiers.misplaced",
        category="modifiers",
        name="Misplaced modifier (error)",
        tier=TIER_ADVANCED,
        explanation=(
            "Place a modifier next to the word it modifies. Limiting words such as "
            "'only', 'almost', and 'just' change meaning depending on position."
        ),
        correct=("She only eats vegetables.", "She eats only vegetables."),
        incorrect=("She almost drove her kids to school every day.",),
        related=("modifiers.dangling",),
    ),
    GrammarRule(
        rule_id="adjectives.order",
        category="modifiers",
        name="Order of cumulative adjectives",
        tier=TIER_ADVANCED,
        explanation=(
            "Multiple adjectives before a noun follow a fixed order that native "
            "speakers apply unconsciously: quantity, opinion, size, age, shape, "
            "colour, origin, material, purpose."
        ),
        correct=("a lovely little old rectangular green French silver whittling knife",
                  "three beautiful large antique wooden tables"),
        incorrect=("a green lovely little knife",),
        related=("pos.adjective", "punctuation.comma_coordinate_adjectives"),
    ),
    GrammarRule(
        rule_id="parallelism.structure",
        category="modifiers",
        name="Parallel structure",
        tier=TIER_ADVANCED,
        explanation=(
            "Items in a list, comparison, or correlative pair must share the same "
            "grammatical form."
        ),
        correct=("She likes reading, writing, and painting.", "He wants not only to travel but also to write."),
        incorrect=("She likes reading, writing, and to paint.",),
        related=("punctuation.comma_series",),
    ),
]

_PUNCTUATION = [
    GrammarRule(
        rule_id="punctuation.end_marks",
        category="punctuation",
        name="End punctuation",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Statements and commands end with a period, direct questions with a "
            "question mark, and exclamations with an exclamation point."
        ),
        correct=("She left.", "Did she leave?", "Watch out!"),
        incorrect=("She asked did she leave?",),
        related=("punctuation.capitalization",),
    ),
    GrammarRule(
        rule_id="punctuation.capitalization",
        category="punctuation",
        name="Capitalization",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Capitalize the first word of a sentence, proper nouns and adjectives, "
            "titles before names, and the pronoun 'I'."
        ),
        correct=("I visited Paris in June.", "We met Dr. Rao on Tuesday."),
        incorrect=("i visited paris in june.",),
        related=("punctuation.end_marks",),
    ),
    GrammarRule(
        rule_id="punctuation.comma_series",
        category="punctuation",
        name="Commas in a series",
        tier=TIER_FOUNDATIONAL,
        explanation="Separate three or more items in a list with commas.",
        correct=("I bought apples, oranges, and pears.",),
        incorrect=("I bought apples oranges and pears.",),
        related=("punctuation.oxford_comma", "parallelism.structure"),
    ),
    GrammarRule(
        rule_id="punctuation.oxford_comma",
        category="punctuation",
        name="Oxford (serial) comma",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "The comma before the final conjunction in a series is a style choice, "
            "but it removes genuine ambiguity and is recommended."
        ),
        correct=("I thanked my parents, Beyonce, and God.",),
        incorrect=("I thanked my parents, Beyonce and God.",),
        related=("punctuation.comma_series",),
    ),
    GrammarRule(
        rule_id="punctuation.comma_splice",
        category="punctuation",
        name="Comma splice (error)",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Two independent clauses cannot be joined by a comma alone. Use a period, "
            "a semicolon, or a comma plus a coordinating conjunction."
        ),
        correct=("It was late, so we left.", "It was late; we left."),
        incorrect=("It was late, we left.",),
        related=("sentence.run_on", "punctuation.semicolon"),
    ),
    GrammarRule(
        rule_id="punctuation.comma_introductory",
        category="punctuation",
        name="Comma after an introductory element",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Use a comma after an introductory clause, long phrase, or transitional "
            "word that precedes the main clause."
        ),
        correct=("After the storm passed, we went outside.", "However, the result held."),
        incorrect=("After the storm passed we went outside.",),
        related=("sentence.complex",),
    ),
    GrammarRule(
        rule_id="punctuation.comma_nonrestrictive",
        category="punctuation",
        name="Commas around non-restrictive elements",
        tier=TIER_ADVANCED,
        explanation=(
            "Set off non-essential information with paired commas. Omitting them "
            "changes the meaning from 'extra detail' to 'which specific one'."
        ),
        correct=("My sister, who lives in Goa, is a doctor.",),
        incorrect=("My sister, who lives in Goa is a doctor.",),
        related=("clauses.restrictive_nonrestrictive",),
    ),
    GrammarRule(
        rule_id="punctuation.comma_coordinate_adjectives",
        category="punctuation",
        name="Commas between coordinate adjectives",
        tier=TIER_ADVANCED,
        explanation=(
            "Use a comma between adjectives that independently modify the noun (test: "
            "'and' fits between them, or they can be reversed). Use no comma for "
            "cumulative adjectives."
        ),
        correct=("a dark, stormy night", "three old wooden chairs"),
        incorrect=("three, old, wooden chairs",),
        related=("adjectives.order",),
    ),
    GrammarRule(
        rule_id="punctuation.semicolon",
        category="punctuation",
        name="Semicolon",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "A semicolon joins two closely related independent clauses without a "
            "conjunction, and separates list items that already contain commas."
        ),
        correct=("I have a test tomorrow; I can't go out.",),
        incorrect=("Although I have a test; I can't go out.",),
        related=("punctuation.comma_splice", "punctuation.colon"),
    ),
    GrammarRule(
        rule_id="punctuation.colon",
        category="punctuation",
        name="Colon",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "A colon introduces a list, explanation, or elaboration, and what precedes "
            "it must be a complete independent clause."
        ),
        correct=("She had one goal: to win.",),
        incorrect=("The ingredients are: flour, sugar, and eggs.",),
        related=("punctuation.semicolon",),
    ),
    GrammarRule(
        rule_id="punctuation.apostrophe_possession",
        category="punctuation",
        name="Apostrophes for possession",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Add 's to singular nouns (including those ending in s), and an apostrophe "
            "alone to plural nouns already ending in s. Never use an apostrophe to "
            "form a plural."
        ),
        correct=("the cat's toy", "the cats' toys", "James's book", "the children's room"),
        incorrect=("the cat's are hungry", "banana's for sale"),
        related=("punctuation.apostrophe_contraction", "confusions.its_its"),
    ),
    GrammarRule(
        rule_id="punctuation.apostrophe_contraction",
        category="punctuation",
        name="Apostrophes in contractions",
        tier=TIER_FOUNDATIONAL,
        explanation="An apostrophe marks omitted letters in a contraction.",
        correct=("it's (it is)", "don't (do not)", "they're (they are)"),
        incorrect=("dont", "wont"),
        related=("confusions.its_its", "confusions.there_their_theyre"),
    ),
    GrammarRule(
        rule_id="punctuation.quotation",
        category="punctuation",
        name="Quotation marks",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Enclose direct speech and quoted material in quotation marks. In American "
            "usage, periods and commas go inside the closing quotation mark."
        ),
        correct=('She said, "We are leaving."',),
        incorrect=('She said that "they were leaving".',),
        related=("punctuation.end_marks",),
    ),
    GrammarRule(
        rule_id="punctuation.hyphen_compound",
        category="punctuation",
        name="Hyphens in compound modifiers",
        tier=TIER_ADVANCED,
        explanation=(
            "Hyphenate a compound modifier that precedes the noun it modifies, but "
            "not one that follows. Do not hyphenate after an -ly adverb."
        ),
        correct=("a well-known author", "The author is well known.", "a highly regarded study"),
        incorrect=("a highly-regarded study",),
        related=("adjectives.order",),
    ),
]

_NUMBER = [
    GrammarRule(
        rule_id="number.regular_plurals",
        category="number",
        name="Regular plural formation",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Most nouns add -s; nouns ending in s, sh, ch, x, or z add -es; nouns "
            "ending in consonant + y change y to ies."
        ),
        correct=("cats", "boxes", "cities", "churches"),
        incorrect=("citys", "boxs"),
        related=("number.irregular_plurals",),
    ),
    GrammarRule(
        rule_id="number.irregular_plurals",
        category="number",
        name="Irregular plurals",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Some nouns form plurals by vowel change, by an older -en ending, by "
            "retaining a Latin or Greek pattern, or not at all (see IRREGULAR_PLURALS)."
        ),
        correct=("children", "feet", "criteria", "sheep", "analyses"),
        incorrect=("childs", "foots", "sheeps"),
        related=("number.regular_plurals",),
    ),
    GrammarRule(
        rule_id="number.countable_uncountable",
        category="number",
        name="Countable vs uncountable nouns",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Countable nouns take plurals and 'a/an'; uncountable nouns (water, "
            "information, advice, equipment) do not, and are quantified with phrases "
            "like 'a piece of'."
        ),
        correct=("three pieces of advice", "much information", "many books"),
        incorrect=("three advices", "many informations"),
        related=("comparison.fewer_less", "articles.zero_article"),
    ),
]

_CONFUSIONS = [
    GrammarRule(
        rule_id="confusions.its_its",
        category="common_confusions",
        name="its vs it's",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "'Its' is the possessive determiner; \"it's\" is a contraction of 'it is' "
            "or 'it has'. Test by expanding to 'it is' -- if that fails, use 'its'."
        ),
        correct=("The dog wagged its tail.", "It's raining."),
        incorrect=("The dog wagged it's tail.", "Its raining."),
        related=("punctuation.apostrophe_contraction", "pronouns.possessive"),
    ),
    GrammarRule(
        rule_id="confusions.there_their_theyre",
        category="common_confusions",
        name="there vs their vs they're",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "'There' indicates place or existence, 'their' shows possession, and "
            "\"they're\" contracts 'they are'."
        ),
        correct=("They're going to their house over there.",),
        incorrect=("Their going to they're house over there.",),
        related=("punctuation.apostrophe_contraction",),
    ),
    GrammarRule(
        rule_id="confusions.your_youre",
        category="common_confusions",
        name="your vs you're",
        tier=TIER_FOUNDATIONAL,
        explanation="'Your' shows possession; \"you're\" contracts 'you are'.",
        correct=("You're wearing your jacket.",),
        incorrect=("Your wearing you're jacket.",),
        related=("confusions.its_its",),
    ),
    GrammarRule(
        rule_id="confusions.affect_effect",
        category="common_confusions",
        name="affect vs effect",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "'Affect' is normally the verb (to influence); 'effect' is normally the "
            "noun (a result). 'Effect' can be a verb meaning to bring about."
        ),
        correct=("The rain will affect the game.", "The effect was noticeable.", "to effect change"),
        incorrect=("The rain will effect the game.",),
        related=(),
    ),
    GrammarRule(
        rule_id="confusions.then_than",
        category="common_confusions",
        name="then vs than",
        tier=TIER_FOUNDATIONAL,
        explanation="'Then' relates to time or sequence; 'than' is used for comparison.",
        correct=("She is taller than I am.", "We ate, then we left."),
        incorrect=("She is taller then I am.",),
        related=("comparison.comparative",),
    ),
    GrammarRule(
        rule_id="confusions.have_of",
        category="common_confusions",
        name="have vs of after modals",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "The contraction \"'ve\" in 'could've' sounds like 'of', but the correct "
            "written form is always 'have'."
        ),
        correct=("I could have gone.",),
        incorrect=("I could of gone.",),
        related=("modals.perfect",),
    ),
    GrammarRule(
        rule_id="confusions.lie_lay",
        category="common_confusions",
        name="lie vs lay",
        tier=TIER_ADVANCED,
        explanation=(
            "'Lie' is intransitive (lie/lay/lain) and takes no object; 'lay' is "
            "transitive (lay/laid/laid) and requires one. The past tense of 'lie' "
            "being 'lay' is the source of the confusion."
        ),
        correct=("I lie down.", "I lay the book down.", "Yesterday I lay down."),
        incorrect=("I lay down now.", "I laid down yesterday."),
        related=("verbs.transitive_intransitive", "verbs.irregular"),
    ),
    GrammarRule(
        rule_id="confusions.who_that",
        category="common_confusions",
        name="who vs that",
        tier=TIER_INTERMEDIATE,
        explanation="Use 'who' for people and 'that' or 'which' for things.",
        correct=("The woman who called", "The book that arrived"),
        incorrect=("The woman that called is preferred in careful writing.",),
        related=("clauses.relative",),
    ),
]

_DISCOURSE = [
    GrammarRule(
        rule_id="discourse.transitions",
        category="discourse",
        name="Transitional expressions",
        tier=TIER_INTERMEDIATE,
        explanation=(
            "Transitions (however, therefore, moreover, nevertheless) signal the "
            "logical relationship between sentences. They are adverbs, not "
            "conjunctions, so they cannot join two clauses with only a comma."
        ),
        correct=("It rained; however, we continued.", "It rained. However, we continued."),
        incorrect=("It rained, however we continued.",),
        related=("punctuation.comma_splice", "punctuation.semicolon"),
    ),
    GrammarRule(
        rule_id="discourse.cohesion",
        category="discourse",
        name="Cohesion across sentences",
        tier=TIER_ADVANCED,
        explanation=(
            "Connected prose maintains reference chains: pronouns, repeated key terms, "
            "and definite articles point back to what has already been introduced. "
            "Without them, grammatical sentences still fail to form a coherent text."
        ),
        correct=("A study examined coral bleaching. The study found rising temperatures were the main cause.",),
        incorrect=("A study examined coral bleaching. A study found rising temperatures were a cause.",),
        related=("articles.definite_indefinite", "pronouns.ambiguous_reference"),
    ),
    GrammarRule(
        rule_id="questions.inversion",
        category="discourse",
        name="Question formation",
        tier=TIER_FOUNDATIONAL,
        explanation=(
            "Yes/no questions invert the subject and auxiliary, inserting 'do' if no "
            "auxiliary is present. Wh- questions place the question word first."
        ),
        correct=("Is she reading?", "Do you know the answer?", "Where did they go?"),
        incorrect=("You know the answer?", "Where they went?"),
        related=("sentence.word_order", "pos.auxiliary"),
    ),
    GrammarRule(
        rule_id="syntax.inversion",
        category="discourse",
        name="Inversion after negative adverbials",
        tier=TIER_ADVANCED,
        explanation=(
            "When a negative or restrictive adverbial is fronted for emphasis, the "
            "subject and auxiliary invert."
        ),
        correct=("Never had I seen such a thing.", "Rarely does he speak."),
        incorrect=("Never I had seen such a thing.",),
        related=("sentence.word_order",),
    ),
]

ALL_RULES: tuple[GrammarRule, ...] = tuple(
    _PARTS_OF_SPEECH
    + _SENTENCE_STRUCTURE
    + _AGREEMENT
    + _ARTICLES
    + _PREPOSITIONS
    + _TENSE
    + _VERBS
    + _PRONOUNS
    + _COMPARISON
    + _MODALS
    + _VOICE_MOOD
    + _CLAUSES
    + _MODIFIERS
    + _PUNCTUATION
    + _NUMBER
    + _CONFUSIONS
    + _DISCOURSE
)


# ===========================================================================
# Reference tables -- lookup data the checker consults directly
# ===========================================================================

# base form -> (simple past, past participle)
IRREGULAR_VERBS: dict[str, tuple[str, str]] = {
    "be": ("was/were", "been"), "become": ("became", "become"), "begin": ("began", "begun"),
    "break": ("broke", "broken"), "bring": ("brought", "brought"), "build": ("built", "built"),
    "buy": ("bought", "bought"), "catch": ("caught", "caught"), "choose": ("chose", "chosen"),
    "come": ("came", "come"), "cost": ("cost", "cost"), "cut": ("cut", "cut"),
    "do": ("did", "done"), "draw": ("drew", "drawn"), "drink": ("drank", "drunk"),
    "drive": ("drove", "driven"), "eat": ("ate", "eaten"), "fall": ("fell", "fallen"),
    "feel": ("felt", "felt"), "find": ("found", "found"), "fly": ("flew", "flown"),
    "forget": ("forgot", "forgotten"), "get": ("got", "gotten"), "give": ("gave", "given"),
    "go": ("went", "gone"), "grow": ("grew", "grown"), "have": ("had", "had"),
    "hear": ("heard", "heard"), "hold": ("held", "held"), "keep": ("kept", "kept"),
    "know": ("knew", "known"), "lay": ("laid", "laid"), "lead": ("led", "led"),
    "leave": ("left", "left"), "lie": ("lay", "lain"), "lose": ("lost", "lost"),
    "make": ("made", "made"), "mean": ("meant", "meant"), "meet": ("met", "met"),
    "pay": ("paid", "paid"), "put": ("put", "put"), "read": ("read", "read"),
    "ride": ("rode", "ridden"), "ring": ("rang", "rung"), "rise": ("rose", "risen"),
    "run": ("ran", "run"), "say": ("said", "said"), "see": ("saw", "seen"),
    "sell": ("sold", "sold"), "send": ("sent", "sent"), "set": ("set", "set"),
    "shake": ("shook", "shaken"), "shine": ("shone", "shone"), "show": ("showed", "shown"),
    "sing": ("sang", "sung"), "sink": ("sank", "sunk"), "sit": ("sat", "sat"),
    "sleep": ("slept", "slept"), "speak": ("spoke", "spoken"), "spend": ("spent", "spent"),
    "stand": ("stood", "stood"), "steal": ("stole", "stolen"), "swim": ("swam", "swum"),
    "take": ("took", "taken"), "teach": ("taught", "taught"), "tear": ("tore", "torn"),
    "tell": ("told", "told"), "think": ("thought", "thought"), "throw": ("threw", "thrown"),
    "understand": ("understood", "understood"), "wear": ("wore", "worn"),
    "win": ("won", "won"), "write": ("wrote", "written"),
}

IRREGULAR_PLURALS: dict[str, str] = {
    "child": "children", "person": "people", "man": "men", "woman": "women",
    "tooth": "teeth", "foot": "feet", "goose": "geese", "mouse": "mice",
    "ox": "oxen", "louse": "lice",
    # unchanged plurals
    "sheep": "sheep", "deer": "deer", "fish": "fish", "series": "series",
    "species": "species", "aircraft": "aircraft", "salmon": "salmon",
    # classical patterns
    "analysis": "analyses", "basis": "bases", "crisis": "crises", "thesis": "theses",
    "hypothesis": "hypotheses", "diagnosis": "diagnoses", "parenthesis": "parentheses",
    "criterion": "criteria", "phenomenon": "phenomena", "datum": "data",
    "medium": "media", "curriculum": "curricula", "bacterium": "bacteria",
    "index": "indices", "appendix": "appendices", "matrix": "matrices",
    "vertex": "vertices", "cactus": "cacti", "fungus": "fungi", "nucleus": "nuclei",
    "stimulus": "stimuli", "syllabus": "syllabi", "radius": "radii",
    "half": "halves", "knife": "knives", "leaf": "leaves", "life": "lives",
    "loaf": "loaves", "shelf": "shelves", "thief": "thieves", "wolf": "wolves",
    "wife": "wives", "self": "selves",
}

# Modal -> (primary meaning, example)
MODAL_MEANINGS: dict[str, tuple[str, str]] = {
    "can": ("ability or informal permission", "She can swim."),
    "could": ("past ability, polite request, or possibility", "Could you help me?"),
    "may": ("formal permission or possibility", "You may begin."),
    "might": ("weaker possibility", "It might rain."),
    "must": ("strong obligation or confident deduction", "You must stop."),
    "shall": ("formal future or offer (chiefly British)", "Shall we begin?"),
    "should": ("advice, expectation, or mild obligation", "You should rest."),
    "will": ("future, willingness, or prediction", "I will call you."),
    "would": ("hypothetical, past habit, or polite request", "I would go if I could."),
    "ought to": ("moral obligation", "You ought to apologize."),
}

# Confusable pair -> a concrete disambiguation test the checker can apply
CONFUSABLE_TESTS: dict[str, str] = {
    "its/it's": "Expand to 'it is'. If the sentence still works, write \"it's\"; otherwise 'its'.",
    "your/you're": "Expand to 'you are'. If it works, write \"you're\"; otherwise 'your'.",
    "their/there/they're": "Expand to 'they are' for \"they're\"; substitute 'our' to test possessive 'their'; otherwise 'there'.",
    "then/than": "If comparing two things, use 'than'; if sequencing in time, use 'then'.",
    "affect/effect": "If a verb meaning 'to influence', use 'affect'; if a noun meaning 'a result', use 'effect'.",
    "fewer/less": "If the noun can be counted individually, use 'fewer'; otherwise 'less'.",
    "who/whom": "Substitute he/him. If 'he' fits, use 'who'; if 'him' fits, use 'whom'.",
    "lie/lay": "If the verb takes a direct object, use 'lay'; if not, use 'lie'.",
    "could of/could have": "Always 'could have' -- \"of\" is never a verb.",
}

# Words that are singular despite looking or feeling plural, used for agreement checks.
ALWAYS_SINGULAR_SUBJECTS: frozenset[str] = frozenset({
    "everyone", "everybody", "everything", "someone", "somebody", "something",
    "anyone", "anybody", "anything", "no one", "nobody", "nothing",
    "each", "either", "neither", "one",
})

# Coordinating conjunctions (FANBOYS) -- used to distinguish a legal compound
# sentence from a comma splice.
COORDINATING_CONJUNCTIONS: frozenset[str] = frozenset(
    {"for", "and", "nor", "but", "or", "yet", "so"}
)

# Conjunctive adverbs, which look like conjunctions but cannot join clauses
# with a comma alone.
CONJUNCTIVE_ADVERBS: frozenset[str] = frozenset({
    "however", "therefore", "moreover", "nevertheless", "furthermore", "consequently",
    "otherwise", "instead", "meanwhile", "thus", "hence", "accordingly", "besides",
})


def rules_by_tier(tier: int) -> tuple[GrammarRule, ...]:
    return tuple(r for r in ALL_RULES if r.tier == tier)


def rule_by_id(rule_id: str) -> GrammarRule | None:
    for rule in ALL_RULES:
        if rule.rule_id == rule_id:
            return rule
    return None


def categories() -> tuple[str, ...]:
    seen: list[str] = []
    for rule in ALL_RULES:
        if rule.category not in seen:
            seen.append(rule.category)
    return tuple(seen)
