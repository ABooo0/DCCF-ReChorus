"""Editable Word equations for the course report's propagation and loss definitions."""

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def node(tag, *children):
    element = OxmlElement(f"m:{tag}")
    for child in children:
        element.append(child)
    return element


def property_value(tag, value):
    element = node(tag)
    element.set(qn("m:val"), value)
    return element


def run(text, *, upright=False):
    value = node("t")
    value.text = text
    if upright:
        return node("r", node("rPr", property_value("sty", "p")), value)
    return node("r", value)


def parts(content):
    return tuple(run(value) if isinstance(value, str) else value for value in content)


def sub(base, lower):
    return node("sSub", node("e", *parts((base,))), node("sub", *parts((lower,))))


def exponent(base, upper):
    return node("sSup", node("e", *parts((base,))), node("sup", *parts((upper,))))


def bar(value):
    return node("bar", node("barPr", property_value("pos", "top")), node("e", *parts((value,))))


def tilde(value):
    return node("acc", node("accPr", property_value("chr", "̃")), node("e", *parts((value,))))


def ratio(numerator, denominator):
    return node("f", node("num", *parts(numerator)), node("den", *parts(denominator)))


def parentheses(*content):
    return node("d", node("e", *parts(content)))


def function(name, *content):
    return node("func", node("fName", run(name, upright=True)), node("e", parentheses(*content)))


def total(lower, *content):
    props = node("naryPr", property_value("chr", "∑"), property_value("limLoc", "undOvr"),
                 property_value("supHide", "1"))
    return node("nary", props, node("sub", *parts((lower,))), node("sup"), node("e", *parts(content)))


def layer():
    return (sub("E", "ℓ+1"), "=", sub("E", "ℓ"), "+", sub("G", "ℓ"), "+", sub("I", "ℓ"), "+",
            sub("G", "A,ℓ"), "+", sub("I", "A,ℓ"))


def edge_weights():
    affinity = exponent(sub("a", "uv"), "V")
    raw = ratio(("1+", function("cos", sub("v", "u"), ",", sub("v", "v"))), ("2",))
    weighted = ratio((exponent(sub("a", "uv"), "V"), sub("π", "uv")),
                     (total("j∈N(u)", exponent(sub("a", "uj"), "V"), sub("π", "uj")),))
    return affinity, "=", raw, ", ", exponent(sub(tilde("A"), "uv"), "V"), "=", weighted


def contrast():
    positive = function("exp", exponent(sub("z", "aa"), "s,ℓ,v"), "/τ")
    negative = function("exp", exponent(sub("z", "ab"), "s,ℓ,v"), "/τ")
    denominator = total(sub("b∈B", "s"), negative)
    sample_mean = (ratio(("1",), ("|", sub("B", "s"), "|")),
                   total(sub("a∈B", "s"), function("log", ratio((positive,), (denominator,)))))
    return (sub("ℒ", "CL"), "=−", total("s∈{u,i}", total("ℓ", total(sub("v∈V", "ℓ"), *sample_mean))))


def temporal_prior():
    return (sub("π", "ui"), "=", "β+(1−β)",
            function("exp", "−", ratio((sub(run("age", upright=True), "ui"),), ("L",))))


def intent_route():
    similarity = ratio((exponent(sub(bar("e"), "n"), "T"), sub(bar("p"), "k")), (sub("τ", "int"),))
    logits = node("func", node("fName", sub(run("softmax", upright=True), "k")),
                  node("e", parentheses(similarity)))
    return (sub("α", "nk"), "=", logits, ", ", exponent(sub("h", "n"), "I"), "=",
            total("k", sub("α", "nk"), sub("p", "k")))


def intent_penalties():
    cosine = exponent(sub(bar("p"), "i"), "T"), sub(bar("p"), "j")
    angular = function("exp", "−4", parentheses("1−", *cosine))
    uniformity = function("log", ratio(("2",), ("K(K−1)",)), total("i<j", angular))
    balance = parentheses(bar("α"), "∥", sub("U", "K"))
    return (sub("ℒ", "M1"), "=", sub("λ", "p"), uniformity, "+", sub("λ", "b"), sub("D", "KL"), balance)


FORMULAS = {
    "layer": layer,
    "edge-weights": edge_weights,
    "contrast": contrast,
    "temporal-prior": temporal_prior,
    "intent-route": intent_route,
    "intent-penalties": intent_penalties,
}


def add_equation(document, name):
    if document.paragraphs:
        document.paragraphs[-1].paragraph_format.keep_with_next = True
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    equation = node("oMath", *parts(FORMULAS[name]()))
    display = node("oMathPara", node("oMathParaPr", property_value("jc", "center")), equation)
    paragraph._p.append(display)
    return paragraph
