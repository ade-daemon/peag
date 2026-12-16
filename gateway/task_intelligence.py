"""
Which level of model a request needs: peag-auto sends it to the lowest tier at that
level or above (tiers.py). Levels go from 1, for the smallest models (about 0.5B
parameters), to 7, for the largest (about 70B); tests/routing_cases.yaml says what
each level is trusted with, and scores this.

The level is the highest that anything in the request calls for: the kind of task
(small talk, a fact, an explanation, code, a proof, a design...), then what makes it
harder (more requirements, scale, length). A short follow-up in a conversation is
judged by what it follows up.
"""
import logging
import re

logger = logging.getLogger(__name__)

LOWEST, HIGHEST = 1, 7


def _rx(*patterns: str) -> re.Pattern:
    """One pattern matching any of these, as whole words, ignoring case."""
    return re.compile(r"(?<![\w-])(?:" + "|".join(patterns) + r")(?![\w-])", re.I)


# ── What a request asks for, by the level it needs ────────────────────────────
# Each is (level, what it is, pattern). The highest level that matches wins.

LANGUAGES = (r"python|javascript|js|typescript|ts|java|go|golang|rust|c\+\+|c#|c|ruby|php|kotlin|swift|"
             r"scala|sql|postgres(?:ql)?|mysql|bash|shell|powershell|react|node(?:\.js)?|html|css|yaml|json")
CODE_THINGS = (r"functions?|scripts?|class(?:es)?|quer(?:y|ies)|programs?|apis?|endpoints?|dockerfiles?|"
               r"tests?|regex(?:es)?|regular expressions?|components?|modules?|loops?|commands?|one-liners?|"
               r"snippets?|methods?|decorators?|cli|bots?|servers?|clients?|crawlers?|parsers?|caches?")

RULES = [
    # 7: research, invention, formal proof, very large work
    (7, "invention", _rx(r"(?:devise|invent|propose|design|develop|create)\s+(?:a\s+)?(?:new|novel)\b[^.?!]{0,60}?"
                         r"(?:algorithm|protocol|scheme|method|technique|collector|architecture|approach)s?",
                         r"(?:propose|devise|invent)\s+(?:an?\s+)?(?:algorithm|protocol|scheme|method)")),
    (7, "formal verification", _rx(r"tla\+?", r"coq", r"isabelle", r"in\s+lean\s*4?", r"formally\s+verif(?:y|ied)",
                                   r"formal\s+specification", r"model[- ]check(?:ing|er)?")),
    (7, "research", _rx(r"research\s+(?:survey|problem)", r"open\s+problem",
                        r"mixing\s+time", r"general\s+equilibrium", r"tight\s+bound", r"uc\s+model")),
    (7, "a complete large system", _rx(
        r"(?:complete|full|entire|whole|production[- ]ready|fully\s+implement(?:ed)?)\s+(?:\w+\s+){0,6}?"
        r"(?:compiler|interpreter|database|kernel|operating\s+system|b\+?\s*tree|paxos|raft|consensus|"
        r"transaction\s+layer|scheduler|replicated\s+log|garbage\s+collector)",
        r"review\s+the\s+(?:whole|entire)\s+design", r"(?:find|fix)\s+(?:and\s+fix\s+)?every\s+\w+\s+bug",
        r"\d,?\d{3}[- ]line")),
    (7, "beyond what can be proved by hand", _rx(r"fermat'?s\s+last\s+theorem", r"ackermann", r"riemann\s+hypothesis",
                                                 r"p\s*(?:=|vs\.?|versus)\s*np", r"lagrangian\b[^.]*\bchao(?:s|tic)")),

    # 6: systems at scale, security analysis, olympiad maths, several jurisdictions
    (6, "a system at scale", _rx(r"globally\s+distributed", r"multi[- ]region", r"(?:three|several|\d+)\s+regions",
                                 r"data\s*cent(?:re|er)s", r"per\s+second", r"\d+\s*(?:k|m)?\s*(?:rps|qps|tps)",
                                 r"(?:writes|reads|requests|transactions|payments|events|messages|queries)\s+a\s+second",
                                 r"planet[- ]scale", r"millions?\s+of\s+users", r"data\s+platform",
                                 r"(?:own|their)\s+country", r"data\s+residency",
                                 r"(?:\\d{1,3}(?:,\\d{3})+|\\d{4,}|\\d+(?:\\.\\d+)?\\s*(?:k|m|million|billion))\\s+(?:\\w+\\s+)?(?:writes|reads|requests|transactions|payments|"
                                 r"events|messages|users)")),
    (6, "a distributed system", _rx(r"(?:design|build|implement|write|create)\b[^.]{0,60}\bdistributed\s+(?:\w+[- ]){0,2}"
                                    r"(?:store|database|queue|cache|log|lock|file\s+system|system|transactions?)")),
    (6, "security analysis", _rx(r"threat\s+model", r"security\s+(?:problems|issues|holes|flaws|analysis|review|audit)",
                                 r"(?:audit|analy[sz]e|assess)\b[^.]{0,40}\b(?:security|vulnerabilit(?:y|ies))",
                                 r"vulnerabilit(?:y|ies)", r"attack\s+trees?", r"memory\s+safety",
                                 r"(?:end[- ]to[- ]end|e2e)\s+encrypt\w*", r"secure\s+(?:it\s+)?against")),
    (6, "olympiad maths", _rx(r"find\s+all\s+(?:functions|integers|pairs|solutions|primes)",
                              r"(?:prove|show)\s+that\b[^.]*\b(?:always|between|for\s+all|every|no\s+others)",
                              r"there\s+are\s+no\s+others", r"undecidable", r"halting\s+problem",
                              r"planar\s+graphs?", r"black[- ]scholes", r"counterfeit")),
    (6, "distributed systems theory", _rx(r"exactly[- ]once", r"lock[- ]free", r"memory\s+order(?:ing)?",
                                          r"byzantine", r"pbft", r"linearizab\w+",
                                          r"(?:raft|paxos)\b[^.]*\b(?:paxos|raft|pbft|zab)")),
    (6, "law in several places", _rx(r"(?:legal|regulatory)\s+(?:memo|risks?|analysis)", r"due\s+diligence",
                                     r"(?:compliance|regulat\w+)\b[^.]*\b(?:countries|jurisdictions|uk\b[^.]*\beu\b)")),
    (6, "a compiler", _rx(r"(?:write|build|implement|design|create)\b[^.]{0,40}\b(?:compiler|type\s+checker)",
                          r"garbage\s+collectors?\b[^.]*\b(?:decides?|design|trade[- ]offs?|pauses?)",
                          r"microservices\b[^.]*\bbank\w*")),

    # 5: hard code, puzzles, expert review, plans with many constraints
    (5, "concurrent code", _rx(r"thread[- ]safe", r"race\s+conditions?\b[^.]*\b(?:fix|find|debug)", r"deadlocks?",
                               r"mutex(?:es)?", r"goroutines?", r"hangs?\s+forever", r"sometimes\s+hangs?",
                               r"concurren(?:t|cy)\s+(?:inserts|writes|access|requests|limit)",
                               r"limits?\s+concurrency", r"atomics?")),
    (5, "parsers and engines", _rx(r"parsers?", r"interpreters?", r"state\s+machines?", r"a\*", r"path\s*finding",
                                   r"lru", r"reconcile\s+loop", r"operator\b[^.]*\bkubernetes|kubernetes\s+operator",
                                   r"web\s+crawler", r"backoff", r"robots\.txt")),
    (5, "a logic puzzle", _rx(r"knights?\s+and\s+knaves?", r"knaves?", r"who\s+sits\s+where", r"who\s+could\s+own",
                              r"(?:sit|sits)\s+in\s+a\s+row", r"houses\s+in\s+a\s+row", r"find\s+the\s+flaw")),
    (5, "expert review", _rx(r"(?:review|assess|analy[sz]e)\b[^.]{0,50}\b(?:contract|clause|agreement|terms|"
                             r"liquidity|balance\s+sheet|accounts)", r"non[- ]compete", r"under\s+(?:uk|us|eu|english|"
                             r"california|nigerian)\s+law", r"differential\s+diagnosis", r"liquidity",
                             r"burns?\s+[£$€]?\d", r"break[- ]even")),
    (5, "a demanding proof", _rx(r"infinitely\s+many", r"derive\s+the\s+closed\s+form", r"closed\s+form",
                                 r"cauchy[- ]schwarz", r"prove\b[^.]*\binequalit(?:y|ies)", r"(?:prove|derive)\b[^.]*\b(?:and\s+use\s+it|"
                                 r"generali[sz]e)")),
    (5, "a protocol in depth", _rx(r"tls(?:\s*1\.[23])?\s+handshake", r"downgrade\s+attacks?",
                                   r"cap\s+theorem\s+precisely", r"leader\s+election", r"network\s+partition",
                                   r"zero[- ]downtime", r"without\s+(?:any\s+)?downtime",
                                   r"without\s+stopping\s+(?:development|production|the\s+service|work)")),
    (5, "work at scale", _rx(r"distributed\s+(?:\w+[- ]){0,2}(?:store|database|queue|cache|log|lock|file\s+system|"
                             r"system|transactions?)s?",
                             r"\d[\d,.]*\s*(?:million|billion|m|bn)\s+(?:rows|records|customers|documents|events|users)",
                             r"(?:billion|million)\s+(?:\w+\s+)?records", r"takes\s+\d+\s+seconds",
                             r"multi[- ]tenant", r"across\s+(?:several|multiple|many|\d+)\s+servers",
                             r"behind\s+a\s+load\s+balancer", r"recurring\s+appointments")),
    (5, "a plan with many parts", _rx(r"across\s+(?:three|four|five|several|\d+)\s+countries",
                                      r"dependencies,?\s+risks", r"who\s+does\s+what",
                                      r"monolith\w*\b[^.]*\b(?:services|microservices)")),

    # 4: real code, debugging, maths, analysis, structured extraction, longer writing
    (4, "debugging", _rx(r"traceback", r"\w*exception", r"\w*error:?", r"errors", r"crash(?:es|ing)?", r"throws",
                         r"raises?\s+(?:an?\s+)?\w*(?:error|exception)", r"(?:script|code|query|app|program|function|page|build)\b[^.]{0,40}\bslow",
                         r"crashloopbackoff", r"doesn'?t\s+(?:compile|work|run)", r"still\s+fails",
                         r"returns?\s+(?:a\s+)?5\d\d", r"why\s+is\s+(?:this|it|my)\b[^.]*\bslow",
                         r"what'?s\s+wrong", r"is\s+wrong", r"how\s+do\s+i\s+make\s+it\s+(?:fast|faster|quicker)",
                         r"optimi[sz]e\s+this", r"refactor", r"returns?\s+duplicates", r"(?:fix|find)\s+the\s+bug")),
    (4, "code that does several things", _rx(r"unit\s+tests?", r"pytest", r"tests?\s+for\s+(?:it|this|them)",
                                             r"with\s+tests", r"write\s+tests", r"type\s+hints",
                                             r"(?:rest|graphql)\s+api", r"crud", r"dockerfile", r"regex|regular\s+expression",
                                             r"bash\s+script", r"python\s+(?:2|3)\b", r"class\s+for",
                                             r"debounce", r"linked\s+list", r"pagination", r"binary\s+search",
                                             r"dijkstra", r"quicksort", r"time\s+complexity", r"o\(\s*(?:log\s*)?n")),
    (4, "maths", _rx(r"prove", r"proof", r"derive", r"probability", r"eigen\w*", r"matri(?:x|ces)",
                     r"show\s+(?:the|your)\s+(?:working|calculation|maths)", r"with\s+the\s+maths",
                     r"how\s+many\s+ways", r"compound(?:ed)?\s+(?:monthly|annually|interest\b[^.]*\bafter)",
                     r"km/h|mph|miles\s+an\s+hour", r"catch(?:es)?\s+up", r"\d\s*x\s*[-+]\s*\d*\s*y",
                     r"[a-z]\s*[-+]\s*\d*\s*[a-z]\s*=", r"all\s+but\s+\d+", r"gradient\s+descent")),
    (4, "analysis", _rx(r"trade[- ]?offs?", r"(?:compare|comparison)\b[^.]*\b(?:and|with|vs\.?|versus)\b",
                        r"recommend\s+one", r"and\s+recommend", r"analy[sz]e", r"main\s+themes",
                        r"biggest\s+growth", r"outliers?", r"when\s+to\s+use\s+each", r"pros\s+and\s+cons\s+of\s+"
                        r"(?:moving|switching|adopting|migrating|using)", r"plain\s+english", r"gdpr|ccpa|hipaa",
                        r"design\s+(?:a|the)\s+(?:database\s+)?schema", r"schema\s+for",
                        r"what\s+should\s+i\s+use\s+instead", r"(?:marketing|business|study|content)\s+plan",
                        r"race\s+condition", r"processes\s+and\s+threads", r"how\s+would\s+you\s+implement")),
    (4, "structured extraction", _rx(r"as\s+json", r"into\s+json", r"to\s+json", r"(?:each|every)\s+line\s+item",
                                     r"extract\s+(?:every|all|each)")),
    (4, "longer writing", _rx(r"essay", r"blog\s+post", r"article", r"cover\s+letter", r"white\s*paper", r"proposal",
                              r"report\s+on", r"persuasive")),

    # 3: explanations, advice, short writing, simple code, summaries
    (3, "an explanation", _rx(r"explain", r"describe", r"how\s+(?:does|do|did|can|could|should|would)",
                              r"why", r"what\s+causes", r"difference\s+between", r"differences?", r"tell\s+me\s+about",
                              r"tips", r"advice", r"what\s+should", r"how\s+to", r"pros\s+and\s+cons",
                              r"teach\s+me", r"in\s+simple\s+terms", r"basics", r"rules\s+of")),
    (3, "writing", _rx(r"(?:write|draft|compose|create|prepare|send|make)\b[^.]{0,40}\b(?:emails?|notes?|messages?|"
                       r"reminders?|posts?|letters?|descriptions?|announcements?|captions?|bios?|replies|reply)",
                       r"poems?", r"haiku", r"limerick", r"story", r"speech", r"toast", r"slogan",
                       r"names?\s+for", r"ideas\s+for", r"theme\s+for", r"interview\s+questions", r"recipe",
                       r"(?:trip|itinerary|workout|schedule|routine)", r"suggest", r"draft", r"compose")),
    (3, "something to write", _rx(r"write\s+(?:a|an|me|the|some)\b")),
    (3, "simple code", _rx(r"(?:write|create|make|generate|give\s+me)\b[^.]{0,40}\b(?:" + CODE_THINGS + r")",
                           r"(?:" + LANGUAGES + r")\b[^.]{0,30}\b(?:" + CODE_THINGS + r")",
                           r"convert\s+this\s+\w+\s+to\s+\w+", r"markdown", r"sql")),
    (3, "a summary", _rx(r"summari[sz]e", r"summary", r"tl;?dr", r"key\s+points", r"bullet\s+points")),
    (3, "an equation", _rx(r"solve\b")),
]

# Small talk: a request made only of these words needs the smallest model
SMALL_TALK = set("""
    hi hello hey hiya yo there good morning afternoon evening night day thanks thank you ty thx so much very
    that's thats all cheers bye goodbye later see talk tomorrow soon ok okay k got it perfect great nice one cool
    yes yeah yep no nope please sure fine alright awesome brilliant lovely wonderful excellent amazing appreciate
    appreciated help the for your how are doing today can hear me am is anyone again a lot done that
    understood makes sense sounds right indeed
""".split())

# A short request of one of these kinds needs only a small model
TRIVIAL = _rx(r"(?:upper|lower)\s*case", r"capitali[sz]e", r"all\s+caps", r"in\s+caps", r"alphabetical\s+order",
              r"bullet(?:ed)?\s+list", r"remove\s+the\s+\w+", r"repeat\s+after\s+me", r"repeat\s+this",
              r"(?:reply|respond|answer)\s+(?:with|only)", r"just\s+(?:reply|say|answer)", r"say\s+['\"]\w+['\"]",
              r"^\W*say\s+\w+\W*$",
              r"count\s+to", r"in\s+digits", r"in\s+words", r"(?:yes|y)\s+or\s+(?:no|n)", r"sort\s+these\s+(?:numbers|words)",
              r"emoji", r"what\s+(?:day|month|year|letter|number)\s+comes\s+(?:after|before)",
              r"is\s+it\s+true\s+that", r"which\s+is\s+(?:bigger|larger|greater|smaller|higher|lower)",
              r"is\s+-?\d+\s+(?:greater|bigger|larger|less|smaller|more)\s+than", r"is\s+-?\d+\s+an?\s+(?:odd|even)")
TINY_SUM = re.compile(r"^\W*(?:what'?s|what\s+is|calculate|compute)?\s*-?\d{1,3}\s*(?:[-+*/x×÷]|plus|minus|times|"
                      r"divided\s+by|multiplied\s+by)\s*-?\d{1,3}\W*$", re.I)
# A translation of one quoted word
ONE_WORD_TRANSLATION = re.compile(r"^\W*translate\s+['\"“]?\w+['\"”]?\s+(?:in)?to\s+\w+\W*$", re.I)

# A question looking up one fact, or a small change to a short text
FACT_QUESTION = re.compile(r"^\W*(?:who|what|when|where|which|how\s+(?:many|much|long|far|old|tall|big)|"
                           r"is|are|does|do|was|were|define|name|list|give\s+me\s+(?:a|an|one|two|three|\d+)|"
                           r"convert|translate|tag|classify|extract|fix\s+the\s+(?:grammar|spelling)|rewrite|"
                           r"shorten|turn\s+this|make\s+this)\b", re.I)
NOT_A_FACT = _rx(r"why", r"how\s+(?:does|do|did|can|could|should|would|to)", r"explain", r"describe",
                 r"difference", r"compare", r"work(?:s)?", r"causes?", r"tips", r"should", r"best", r"recommend",
                 r"pros", r"cons", r"plan", r"steps?", r"examples?")

# Follow-ups in a conversation
ACCEPTING = re.compile(r"^\W*(?:yes|yeah|yep|sure|ok(?:ay)?|please|go\s+ahead|do\s+it|please\s+do|yes\s+please|"
                       r"sounds\s+good)\W*$", re.I)
CHALLENGE = _rx(r"are\s+you\s+sure", r"is\s+that\s+(?:right|correct|true)", r"double[- ]check", r"check\s+again",
                r"that'?s\s+(?:wrong|not\s+right|incorrect)", r"really\?", r"you'?re\s+wrong")
CODE_LIKE = re.compile(r"\bdef\s+\w+\s*\(|\bfunction\b\s*\w*\s*\(|\bselect\b.+\bfrom\b|=>|\bclass\s+\w+|"
                       r"\breturn\b|[{};]\s*$|^\s{4}\S", re.I | re.M)
SIMPLER = _rx(r"summari[sz]e\s+(?:that|this|it)", r"shorter", r"simpler", r"like\s+i'?m\s+(?:five|5|a\s+child)",
              r"in\s+(?:one|two|three|a\s+few)\s+(?:sentences?|lines?|words)", r"tl;?dr")


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'+#.-]+", text.lower())


QUOTED = re.compile(r"\"[^\"]{12,}\"|“[^”]{12,}”|(?<![\w])'[^']{12,}'(?![\w])")


def _instruction(text: str) -> str:
    """
    The request without the material it is about: quoted text, and what follows a
    colon on later lines (pasted code, a document, a table).
    """
    head = re.split(r":\s*\n|:\s+(?=[\[{<\"“'`]|def\b|select\b|function\b)", text, maxsplit=1, flags=re.I)[0]
    return QUOTED.sub('"…"', head)


def _material_words(text: str) -> int:
    return len(_words(text)) - len(_words(_instruction(text)))


def _requirements(instruction: str) -> int:
    """About how many separate things a request asks for: its clauses."""
    text = re.sub(r"\([^)]*\)", "", instruction)       # lists in brackets are one thing
    return (1 + len(re.findall(r",|;|\band\b|\bwith\b|\bincluding\b|\bplus\b", text, re.I))
            + max(0, len(re.findall(r"[.?!](?:\s|$)", text.strip())) - 1))


def _asked_length(text: str) -> int:
    """How many words the answer is asked to be, if it says: '500-word', '10 pages'."""
    words = [int(n.replace(",", "")) for n in re.findall(r"(\d[\d,]*)[- ]word", text, re.I)]
    pages = [int(n) * 500 for n in re.findall(r"(\d+)[- ]pages?", text, re.I)]
    return max(words + pages, default=0)


def assess(prompt: str) -> tuple[int, str]:
    """The level one message needs on its own, and why."""
    text = prompt.strip()
    if not text:
        return LOWEST, "nothing asked"
    instruction = _instruction(text)
    words = _words(instruction)
    material = _material_words(text)

    # The smallest requests
    if len(words) <= 10 and all(w.strip(".,!?'") in SMALL_TALK for w in words if re.search(r"\w", w)):
        return 1, "small talk"

    level, why = 0, ""
    searched = QUOTED.sub('"…"', text)
    for rule_level, name, pattern in RULES:
        if rule_level > level and pattern.search(searched):
            level, why = rule_level, name
    if level < 4 and _word_problem(searched):
        level, why = 4, "a word problem"

    if (level < 3 or why == "something to write") and len(words) <= 14 and material <= 12 and (
            TRIVIAL.search(instruction) or TINY_SUM.match(instruction) or ONE_WORD_TRANSLATION.match(instruction)):
        return 1, "copying, reformatting or a tiny sum"
    # Asking what something is: an explanation at most, however hard the subject
    if level > 3 and len(words) <= 8 and DEFINITION.match(instruction) and not NOT_A_FACT.search(instruction):
        return 3, "what something is"

    # A fact or a small change to a short text
    if level <= 3 and len(words) <= 16 and material <= 12 and FACT_QUESTION.match(instruction) \
            and not NOT_A_FACT.search(instruction) and why not in ("simple code", "writing", "something to write"):
        return 2, "a fact, or a small change to a short text"
    if level == 0:
        level, why = (3, "a general request") if len(words) > 6 or material else (2, "a short question")

    # What makes it harder
    if why in ("simple code", "writing", "something to write", "an explanation") and level == 3 and _requirements(instruction) >= 3:
        level, why = 4, f"{why} with several requirements"
    asked = _asked_length(text)
    if asked >= 3000:
        level, why = max(level, 7), f"{asked} words"
    elif asked >= 1200:
        level, why = max(level, 5), f"{asked} words"
    elif asked >= 400:
        level, why = max(level, 4), f"{asked} words"
    if level >= 5 and BUILD_AND_PROVE.search(searched):
        level, why = level + 1, f"{why}, proved correct"
    elif level >= 6 and ALL_OF_IT.search(searched):
        level, why = level + 1, f"{why}, all of it"
    if material > 120 and level < 4:
        level, why = 4, f"{why}, about a long text"
    return min(level, HIGHEST), why


BUILD_AND_PROVE = re.compile(r"\b(?:design|implement|build|write|propose)\b.*\b(?:and|then)\s+(?:prove|show)\b",
                             re.I | re.S)
# All of something big: a complete design, a full specification
ALL_OF_IT = _rx(r"(?:complete|full|entire|whole|production[- ]ready|end[- ]to[- ]end)\s+(?:\w+\s+){0,2}?"
                r"(?:implementation|system|design|specification|spec|threat\s+model|architecture|analysis|"
                r"document|migration|platform|test\s+suite)")
NUMBER = re.compile(r"[£$€]?\d[\d,.]*%?")
QUANTITY_QUESTION = _rx(r"how\s+(?:much|many|long|far|old)", r"when\s+(?:does|do|will|is)", r"what\s+(?:is|are)\s+the\s+"
                        r"(?:total|cost|price|probability|chance|speed|distance|answer)", r"which\s+(?:month|year|day)")


def _word_problem(text: str) -> bool:
    """A question about quantities, given in several sentences with several numbers."""
    sentences = len(re.findall(r"[.?!](?:\s|$)", text.strip()))
    return sentences >= 2 and len(NUMBER.findall(text)) >= 2 and bool(QUANTITY_QUESTION.search(text))


DEFINITION = re.compile(r"^\W*(?:what\s+(?:is|are|was|does|do)|what'?s|define|who\s+(?:is|was|invented|wrote)|"
                        r"meaning\s+of)\b", re.I)


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if part.get("type") == "text")
    return content or ""


def level_for(messages: list[dict], is_agent: bool = False) -> int:
    """The lowest level of model that can answer the conversation's last message well."""
    level, why = judge(messages, is_agent)
    logger.info(f"Level {level}: {why}")
    return level


def judge(messages: list[dict], is_agent: bool = False) -> tuple[int, str]:
    """level_for's level, and why: the kind of request it is (see learning.py)."""
    turns = [(m.get("role"), _text(m.get("content"))) for m in messages if m.get("role") in ("user", "assistant")]
    asked = [text for role, text in turns if role == "user"]
    if not asked:
        return 2, "nothing asked"
    level, why = assess(asked[-1])

    # A follow-up: judged by what it follows up
    if len(asked) > 1 and len(_words(asked[-1])) <= 25:
        topic = max(assess(text)[0] for text in asked[-3:-1])
        last_reply = next((text for role, text in reversed(turns) if role == "assistant"), "")
        offered = "?" in last_reply or re.search(r"\b(?:i\s+can|shall\s+i|would\s+you\s+like|want\s+me\s+to)\b",
                                                 last_reply, re.I)
        code_so_far = any(CODE_LIKE.search(text) for _, text in turns[:-1])
        if CHALLENGE.search(asked[-1]):
            level, why = max(level, topic), "checking the answer"
        elif why == "small talk":
            if ACCEPTING.match(asked[-1]) and offered:
                level, why = max(topic, 4 if code_so_far else topic), "yes to what was offered"
        elif SIMPLER.search(asked[-1]):
            level, why = min(topic, 3), "a shorter or simpler version"
        elif code_so_far:
            level, why = max(level, topic, 4), "a change to the code so far"
        elif topic > level:
            level, why = topic, "a follow-up"

    # An agent also follows its instructions and reads what its tools found
    if is_agent and level < 2:
        level, why = 2, "an agent"
    return level, why


def is_chat_housekeeping(prompt: str) -> bool:
    """
    Whether a prompt is one that Open WebUI sends by itself around a chat: naming
    it, tagging it, suggesting follow-ups or search queries. Nothing else in the
    request marks these, but its built-in prompts all have this layout. Their long
    instructions would make them look like they need a large model.
    """
    return prompt.startswith("### Task:") and "<chat_history>" in prompt


def extract_prompt(messages: list[dict]) -> str:
    """Extract the last user message from OpenAI-format messages array."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _text(msg.get("content", ""))
    return ""
