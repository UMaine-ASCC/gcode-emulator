import gcode_emulator as gr
from .fixtures import (
    default_syntax_minimal_line,
    default_syntax_line_parameters,
    default_syntax_line_parameterized_fn_expression,
    test_CEAD_IC_line,
    default_syntax_line_expresssion,
)


def test_line_is_modal_group(default_syntax_minimal_line):
    line_is_modal_group, _ = gr.preprocess.line_is_modal_group(
        default_syntax_minimal_line
    )
    assert not line_is_modal_group

    line_is_modal_group, _ = gr.preprocess.line_is_modal_group("G1 M12 G3")
    assert line_is_modal_group


def test_line_declares_parameters():
    line = "#<x_offset> = 100."
    is_parameter_declaration, parameters = gr.preprocess.line_declares_parameters(line)
    assert is_parameter_declaration
    assert parameters["x_offset"] == 100.0


def test_parameter_replace(default_syntax_line_parameters):
    line, parameters = default_syntax_line_parameters
    line = gr.preprocess.line_insert_parameters(line, parameters)
    assert line == "G1 X10 Y20 F100"


def test_insert_expression(default_syntax_line_expresssion):
    line = gr.preprocess.line_insert_generic_expressions(
        default_syntax_line_expresssion
    )
    assert line == f"G1 X{10 + (2*3 + (1+1))}"


def test_insert_expression_parameterized(
    default_syntax_line_parameterized_fn_expression,
):
    line, parameters = default_syntax_line_parameterized_fn_expression
    line = gr.preprocess.line_insert_parameters(line, parameters)
    line = gr.preprocess.line_insert_generic_expressions(line)
    line = gr.preprocess.line_insert_function_expressions(line)
    assert line == "G1 X10 A0.0"


def test_nested_expression():
    line = "G1 X[10 + COS[90 + [2 * 45]]]"
    line = gr.preprocess.line_insert_generic_expressions(line)
    line = gr.preprocess.line_insert_function_expressions(line)
    assert line == "G1 X9.0"


def test_parameter_replace_cead_IC(test_CEAD_IC_line):
    line, params = test_CEAD_IC_line
    clean_line = gr.preprocess.line_insert_parameters(
        line, params, flavor=gr.syntax.flavors["cead"]
    )
    assert (
        clean_line
        == "N56 X-25. Y274.377 Z3. A=0.0 B=0.0 C=0.0 ELX=2243.376850 E=IC(0.242 * 1.2)"
    )


def test_ingersoll_function_expressions():
    flavor = gr.syntax.flavors["ingersoll"]

    line = "N1 EXTRUDER(100)"
    assert gr.preprocess.line_insert_function_expressions(line, flavor) == "N1 E100"

    line = "N1 EXTRUDERB(True)"
    assert gr.preprocess.line_insert_function_expressions(line, flavor) == "N1 E1"

    line = "N1 EXTRUDERB(False)"
    assert gr.preprocess.line_insert_function_expressions(line, flavor) == "N1 E0"

    line = "N229 G1 X1 CA=24.332/1000"
    assert (
        gr.preprocess.line_insert_function_expressions(line, flavor)
        == "N229 G1 X1 CA0.024332"
    )
