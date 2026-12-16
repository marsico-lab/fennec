"""Convert CMsiRNAdb (He et al. 2026) into FENNEC input format.

CMsiRNAdb stores chemistry as per-position English names in
``Modification_Types_{Antisense,Sense}_strand``, e.g.

    1*2'-O-Methylcytidine || 2*2'-Fluoro-3'-Phosphorothioate uridine || ...

The names are compositional, so they are parsed by rule rather than by a lookup table.
One position name can describe several FENNEC tokens -- a 5' cap, a linkage, a residue,
a 3' linkage and a conjugate -- so :func:`parse_mod_name` returns an ordered token list.

Backbone follows FENNEC's sequence convention: phosphorothioate is a standalone ``s``
token after the residue it follows, plain phosphate is implicit, and 5'-terminal
modifications (vinyl phosphonate, methylene/cyclopropyl phosphonate) lead the strand.

Label: CMsiRNAdb reports ``Inhibition`` (% knockdown); FENNEC predicts % mRNA
remaining, so the target is ``100 - Inhibition``.

Schema: residues that need a channel beyond the legacy 27 emit a terminal_v3 token
(``Aeo`` MOE, ``Af4t`` 2'-F-4'-thio, ``^dT`` reverse linkage, ``a2n`` 2-aminoadenine,
``psu`` pseudouridine, ``Utn`` threofuranosyl, ``MP``/``CP`` phosphonates, ``L961``).
Strands containing any of those must be encoded with ``chemistry_schema='terminal_v3'``;
everything else still encodes under ``terminal_v2``. :func:`strand_schema` reports which.

The parser FAILS CLOSED: anything it cannot account for returns None and the whole
strand is rejected, because an approximate mapping would silently relabel the
chemistry the model is scored on. Deliberately refused, and why:
  5'-O-cyclopentylcarbamoyl  -- a cap with no FENNEC channel
  (C6NH-L15U ...)            -- vendor C6-amino linker numbering, undocumented
  3'-O-methyl / 2'-5' linked -- no sugar or linkage channel
  'Y1', 'ademA-GaNAc'        -- damaged or unidentifiable source strings
  LNA/UNA on any sugar other than ribose or 2'-O-methyl ribose -- no channel pair

LNA/UNA on a 2'-O-methyl residue is NOT refused. terminal_v3 carries the lock as a
flag beside the 2'-O-methyl body bits ('cln', 'aun'), because the legacy sugar
one-hot block holds only one of the two substituents. On unsubstituted ribose the
lock still uses that block, as '+C' / '-A'.
"""
from __future__ import annotations

import re

from fennec.helm_converter import helm_component_to_fennec
from fennec.chemistry_encoding import split_extension_token

# base words, longest-first so 'uridine' cannot shadow 'pseudouridine'
BASES = (
    # phrases are written in _norm form: lowercase, hyphens flattened to spaces
    ("pseudouridine", "PSEUDO"), ("5 methyluridine", "T"), ("5 methylcytidine", "C"),
    ("adenosine", "A"), ("uridine", "U"), ("cytidine", "C"), ("guanosine", "G"),
    ("thymidine", "T"), ("inosine", "I"),
    ("adenine", "A"), ("uracil", "U"), ("cytosine", "C"), ("guanine", "G"), ("thymine", "T"),
)
SINGLE_LETTER_BASES = {"a": "A", "u": "U", "c": "C", "g": "G", "t": "T", "i": "I"}
# 5' caps that occupy their own residue position
CAPS = (("inverted abasic deoxyribose", "Y44"), ("inverted abasic", "Y44"), ("abasic", "Y34"))
# 5'-terminal groups, emitted before the residue
TERMINALS = (("5' vinyl (e) phosphonate", "VP"), ("vinyl phosphonate", "VP"),
             ("4' o methylene phosphonate", "MP"), ("methylene phosphonate", "MP"),
             ("cyclopropyl phosphonate", "CP"))
# (phrase, sugar_type, sugar_mod) for chemistry the legacy channels express
SUGARS = (
    ("2' o hexadecyl", "r", "hd"),
    ("2' o methoxyethyl", "r", "EO"), ("2' methoxyethyl", "r", "EO"), ("methoxyethyl", "r", "EO"),
    ("4' thio", "r", "THIO4"),
    ("(l) a threofuranosyl", "r", "TNA"), ("threofuranosyl", "r", "TNA"),
    ("ethylene glycol nucleic acid", "gn", ""), ("glycol nucleic acid", "gn", ""),
    ("unlocked nucleic acid", "r", "-"), ("locked nucleic acid", "r", "+"),
    ("2' o n methylacetamide", "r", "am"),
    ("2' o methyl", "r", "2OMe"), ("2' methoxy", "r", "2OMe"), ("2' o me", "r", "2OMe"),
    ("2' fluoro", "r", "f"), ("2' deoxy", "d", ""), ("deoxy", "d", ""),
)
CONJUGATES = (("n [tris(galnac alkyl) amidodecanoyl)] 4 hydroxyprolinol", "L961"),
              ("hyp (galnac alkyl)3", "L961"),
              ("n acetyl galactosamine", "L96"), ("n acetylgalactosamine", "L96"),
              ("galnac", "L96"))
# chemistry with no FENNEC channel; see the module docstring
UNREPRESENTABLE = ("cyclopentylcarbamoyl", "c6nh", "2' 5'", "3' o methyl", "3' o me",
                   "y1", "adema", "reverse nucleotide", "xylofuranosyl", "beta l")
PS_ALIASES = ("3' phosphorothioate", "3' thiophosphate", "phosphorothioate")
# Text that may legitimately remain once every chemistry token has been consumed.
BENIGN_RESIDUAL = frozenset({
    "", "ribose", "phosphate", "ribose phosphate", "monophosphate", "5 monophosphate",
    "in the sp configuration", "in the rp configuration", "r", "(r)", "l", "modified with",
    "in", "5 phosphate",
})
NOISE_WORDS = ("phosphate", "linkage", "nucleotide", "nucleoside", "modified", "modification",
               "monophosphate", "and", "with", "in", "the", "sp", "rp", "configuration", "ribose")
# 2'-O-methyl residues, which FENNEC writes in lower case. A lock on one of these needs
# a terminal_v3 flag; the legacy sugar one-hot can hold the methyl or the lock, not both.
LOCK_SUFFIX = {"+": "ln", "-": "un"}


def _norm(name: str) -> str:
    """Lowercase, punctuation-flattened form the phrase tables are written against."""
    s = str(name).strip().lower()
    s = re.sub(r"^\s*\d+\s*\*", "", s)          # a leaked '1*' position prefix
    s = s.replace("-", " ").replace("‐", " ").replace("–", " ")
    s = s.replace("α", "a").replace("ψ", "pseudo")
    return re.sub(r"\s+", " ", s).strip()


def _take(text: str, phrase: str) -> tuple[str, bool]:
    """Remove the first occurrence of ``phrase``; report whether it was there."""
    index = text.find(phrase)
    if index < 0:
        return text, False
    return (text[:index] + " " + text[index + len(phrase):]), True


def parse_mod_name(name: str) -> list[str] | None:
    """``name`` -> ordered FENNEC tokens, or None when anything is unaccounted for."""
    text = _norm(name)
    if not text:
        return None
    if any(bad in text for bad in UNREPRESENTABLE):
        return None

    # A name that is only a conjugate/linker describes no residue of its own.
    if "hydroxyprolinol" in text:
        return ["L961"]

    # A leading bare 'Phosphorothioate-' is the 5' linkage, not the 3' one.
    leading_ps = bool(re.match(r"phosphorothioate\b", text))
    if leading_ps:
        text = text[len("phosphorothioate"):]

    cap = terminal = None
    for phrase, token in CAPS:
        text, hit = _take(text, phrase)
        if hit:
            cap = token
            break
    for phrase, token in TERMINALS:
        text, hit = _take(text, phrase)
        if hit:
            terminal = token
            break

    # A 5'-phosphorothioate links the cap to the residue, so it trails the cap; a
    # 3'-phosphorothioate trails the residue. Consume the explicit ones first.
    text, five_ps = _take(text, "5' phosphorothioate")
    five_ps = five_ps or leading_ps
    three_ps = False
    for alias in PS_ALIASES:
        text, hit = _take(text, alias)
        if hit:
            three_ps = True
            break

    # Consume every sugar phrase present, in longest-first order, rather than stopping
    # at the first: '2'-deoxy-2'-fluoro-4'-thiocytidine' describes three of them.
    text, inverted = _take(text, "reverse")
    found = []
    for phrase, stype, smod in SUGARS:
        text, hit = _take(text, phrase)
        if hit:
            found.append((stype, smod))
    sugar_type, sugar_mod, extras = "r", "", []
    for stype, smod in found:
        if smod in ("EO", "THIO4", "TNA"):
            extras.append(smod)
        elif smod in ("+", "-"):
            extras.append(smod)
        elif smod:
            if sugar_mod and sugar_mod != smod:
                return None          # two 2' substituents cannot both be represented
            sugar_mod = smod
        if stype != "r":
            sugar_type = stype
    # A lock rides on plain ribose (legacy '+C') or on 2'-O-methyl ribose (terminal_v3
    # 'cln'). Any other sugar underneath it -- 2'-F, deoxy, GNA, hexitol -- has no
    # channel pair, so refuse rather than drop one of the two substituents.
    if ("+" in extras or "-" in extras) and (sugar_mod not in ("", "2OMe") or sugar_type != "r"):
        return None

    text, amino2 = _take(text, "2' amino")
    if not amino2:
        text, amino2 = _take(text, "2 amino")

    conjugate = None
    for phrase, token in CONJUGATES:
        text, hit = _take(text, phrase)
        if hit:
            conjugate = token
            break

    base = None
    for phrase, letter in BASES:
        text, hit = _take(text, phrase)
        if hit:
            base = letter
            break
    if base is None:
        # Bare single-letter positions ('A', 'G-3'-Phosphorothioate') are plain residues.
        stripped = " ".join(text.split())
        if stripped in SINGLE_LETTER_BASES:
            base = SINGLE_LETTER_BASES[stripped]
            text = ""

    # fail closed: anything left over is chemistry this parser did not model
    for word in NOISE_WORDS:
        text = re.sub(rf"\b{re.escape(word)}\b", " ", text)
    text = re.sub(r"\b[0-9]'?\b", " ", text).replace("'", " ")
    if " ".join(text.split()) not in BENIGN_RESIDUAL:
        return None

    tokens = []
    if cap:
        tokens.append(cap)
    if terminal:
        tokens.append(terminal)
    if five_ps:
        tokens.append("s")

    if base is None:
        if not (cap or conjugate or three_ps or terminal):
            return None
        residue = None
    elif base == "PSEUDO":
        residue = "psu"
    elif "EO" in extras:
        residue = base + "eo"
    elif "THIO4" in extras:
        if sugar_mod != "f":
            return None                      # 4'-thio without 2'-F has no channel
        residue = base + "f4t"
    elif "TNA" in extras:
        residue = base + "tn"
    elif amino2:
        if base != "A" or sugar_type != "r" or sugar_mod not in ("", "2OMe"):
            return None
        residue = "a2n" if sugar_mod == "2OMe" else "A2n"
    elif "+" in extras or "-" in extras:
        lock = "+" if "+" in extras else "-"
        if sugar_mod == "2OMe":
            # 2'-O-methyl body + lock flag, e.g. 'Locked Nucleic Acid in
            # 2'-O-Methylcytidine' -> 'cln'. terminal_v3 only.
            methylated = helm_component_to_fennec(base, "r", "2OMe", "p")
            if not methylated:
                return None
            residue = methylated + LOCK_SUFFIX[lock]
        else:
            residue = lock + base
    else:
        try:
            residue = helm_component_to_fennec(base, sugar_type, sugar_mod, "p")
        except Exception:
            return None
        if not residue:
            return None

    if inverted:
        if residue is None:
            return None
        residue = "^" + residue
    if residue:
        tokens.append(residue)
    if three_ps:
        tokens.append("s")
    if conjugate:
        tokens.append(conjugate)
    return tokens or None


def parse_positions(cell: str) -> list[str] | None:
    """``"1*X || 2*Y"`` -> ``['X', 'Y']``, ordered by position. None if unparseable."""
    if not isinstance(cell, str) or "*" not in cell:
        return None
    out: dict[int, str] = {}
    for part in cell.split("||"):
        part = part.strip()
        if "*" not in part:
            continue
        idx, _, nm = part.partition("*")
        try:
            out[int(idx.strip())] = nm.strip()
        except ValueError:
            return None
    if not out:
        return None
    return [out[k] for k in sorted(out)]


def strand_to_fennec(cell: str) -> tuple[str | None, int, int]:
    """CMsiRNAdb per-position cell -> FENNEC notation.

    Returns ``(notation, n_ok, n_total)``. ``notation`` is None if any position
    failed, so a partially-converted strand is never emitted.
    """
    names = parse_positions(cell)
    if not names:
        return None, 0, 0
    tokens: list[str] = []
    n_ok = 0
    for index, name in enumerate(names):
        parsed = parse_mod_name(name)
        if parsed is None:
            return None, n_ok, len(names)
        for position, token in enumerate(parsed):
            # A 5'-terminal group is only meaningful on the first position.
            if token in ("VP", "MP", "CP") and index != 0:
                return None, n_ok, len(names)
            # One internucleotide linkage, described twice: this position's 5'-phosphoro-
            # thioate is the previous position's 3'-phosphorothioate. Emit it once.
            if position == 0 and token == "s" and tokens and tokens[-1] == "s":
                continue
            tokens.append(token)
        n_ok += 1
    return " ".join(tokens), n_ok, len(names)


def strand_schema(notation: str) -> str:
    """Narrowest chemistry schema that can encode ``notation``.

    Delegates to the encoder's own token classifier rather than re-listing the
    terminal_v3 markers here: a duplicated list silently goes stale the next time a
    flag channel is added, and the strand would then be encoded under a schema that
    cannot represent it.
    """
    for token in str(notation).split():
        if split_extension_token(token) != (token, None):
            return "terminal_v3"
    return "terminal_v2"


BACKBONE_TOKENS = {"s", "P", "p", "2p", "VP", "L96", "L10", "L961", "MP", "CP"}


def reverse_strand(notation: str) -> str:
    """Reverse a FENNEC token list at RESIDUE level (3'->5').

    FENNEC stores the passenger reversed -- its own attribution figure calls it the
    "Reverse Passenger", and empirically ``guide ~= complement(passenger_list)`` in
    the training data (median edit 6) rather than ``revcomp`` (13). A naive
    ``tokens[::-1]`` would be wrong because backbone tokens are positional: each
    trails the residue it follows, so they must travel with their residue.
    """
    toks = notation.split()
    units: list[list[str]] = []
    lead: list[str] = []
    for t in toks:
        if t in BACKBONE_TOKENS:
            if units:
                units[-1].append(t)      # trailing backbone belongs to previous residue
            else:
                lead.append(t)           # 5'-terminal modifier, before any residue
        else:
            units.append([t])
    out: list[str] = []
    for u in reversed(units):
        out.extend(u)
    # a 5'-terminal modifier becomes 3'-terminal once reversed
    out.extend(lead)
    return " ".join(out)
