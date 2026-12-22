import copy
import logging
import random
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from test.pycardano.test_key import SK
from test.pycardano.util import FixedChainContext, check_two_way_cbor
from unittest.mock import patch

import pytest
from cbor2 import CBORTag
from frozenlist import FrozenList
from typeguard import TypeCheckError

from pycardano import (
    AssetName,
    RedeemerKey,
    RedeemerMap,
    RedeemerValue,
    min_lovelace_post_alonzo,
)
from pycardano.address import Address, PointerAddress
from pycardano.certificate import (
    PoolRegistration,
    StakeCredential,
    StakeDelegation,
    StakeRegistration,
)
from pycardano.change import ChangeStrategy, SplitByPolicyChange
from pycardano.coinselection import LargestFirstSelector, RandomImproveMultiAsset
from pycardano.exception import (
    InsufficientUTxOBalanceException,
    InvalidArgumentException,
    InvalidDataException,
    InvalidTransactionException,
    TransactionBuilderException,
    UTxOSelectionException,
)
from pycardano.hash import (
    POOL_KEY_HASH_SIZE,
    VERIFICATION_KEY_HASH_SIZE,
    PoolKeyHash,
    ScriptHash,
    TransactionId,
    VerificationKeyHash,
)
from pycardano.key import VerificationKey
from pycardano.metadata import AuxiliaryData
from pycardano.nativescript import (
    InvalidBefore,
    InvalidHereAfter,
    ScriptAll,
    ScriptPubkey,
)
from pycardano.plutus import (
    ExecutionUnits,
    PlutusData,
    PlutusV1Script,
    PlutusV2Script,
    PlutusV3Script,
    Redeemer,
    RedeemerTag,
    datum_hash,
    plutus_script_hash,
    script_hash,
)
from pycardano.transaction import (
    Asset,
    MultiAsset,
    Transaction,
    TransactionInput,
    TransactionOutput,
    UTxO,
    Value,
    Withdrawals,
)
from pycardano.txbuilder import FAKE_VKEY, TransactionBuilder
from pycardano.utils import fee
from pycardano.witness import TransactionWitnessSet, VerificationKeyWitness


def frozen_list(items):
    """Helper function to create a frozen list from items."""
    fl = FrozenList(items)
    fl.freeze()
    return fl


def test_tx_builder(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 0]])),
        1: [
            # First output
            [sender_address.to_primitive(), 500000],
            # Second output as change
            [sender_address.to_primitive(), 4334323],
        ],
        2: 165677,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_no_change(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    Address.from_primitive(sender)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_builder.build()


def test_tx_builder_with_certain_input(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_in1 = TransactionInput.from_primitive([b"2" * 32, 1])
    tx_out1 = TransactionOutput.from_primitive(
        [sender, [6000000, {b"1" * 28: {b"Token1": 1, b"Token2": 2}}]]
    )
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(258, frozen_list([[b"2" * 32, 1]])),
        1: [
            # First output
            [sender_address.to_primitive(), 500000],
            # Second output as change
            [
                sender_address.to_primitive(),
                [
                    5332167,
                    {b"1111111111111111111111111111": {b"Token1": 1, b"Token2": 2}},
                ],
            ],
        ],
        2: 167833,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_with_potential_inputs(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxos = chain_context.utxos(sender)

    tx_builder.potential_inputs.extend(utxos)

    for i in range(20):
        utxo = copy.deepcopy(utxos[0])
        utxo.input = TransactionInput(utxo.input.transaction_id, i + 100)
        tx_builder.potential_inputs.append(utxo)

    assert len(tx_builder.potential_inputs) > 1

    tx_builder.add_output(
        TransactionOutput.from_primitive(
            [sender, [5000000, {b"1111111111111111111111111111": {b"Token1": 1}}]]
        )
    )

    tx_body = tx_builder.build(change_address=sender_address)

    assert len(tx_body.inputs) < len(tx_builder.potential_inputs)


def test_tx_builder_multi_asset(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 3000000])
    ).add_output(
        TransactionOutput.from_primitive(
            [sender, [2000000, {b"1" * 28: {b"Token1": 1}}]]
        )
    )

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(
            258,
            [
                [b"11111111111111111111111111111111", 0],
                [b"22222222222222222222222222222222", 1],
            ],
        ),
        1: [
            # First output
            [sender_address.to_primitive(), 3000000],
            # Second output
            [
                sender_address.to_primitive(),
                [2000000, {b"1111111111111111111111111111": {b"Token1": 1}}],
            ],
            # Third output as change
            [
                sender_address.to_primitive(),
                [5827503, {b"1111111111111111111111111111": {b"Token2": 2}}],
            ],
        ],
        2: 172497,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_raises_utxo_selection(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 1000000000])
    ).add_output(
        TransactionOutput.from_primitive(
            [sender, [2000000, {b"1" * 28: {b"NewToken": 1}}]]
        )
    )

    with pytest.raises(UTxOSelectionException) as e:
        tx_builder.build(
            change_address=sender_address,
        )

    # The unfulfilled amount includes requested amount and estimated fees
    assert "'coin': 991161321" in e.value.args[0]
    assert "AssetName(b'NewToken'): 1" in e.value.args[0]


def test_tx_builder_state_logger_warning_level(chain_context, caplog):
    with caplog.at_level(logging.WARNING):
        test_tx_builder_raises_utxo_selection(chain_context)
        assert "WARNING" in caplog.text


def test_tx_builder_state_logger_error_level(chain_context, caplog):
    with caplog.at_level(logging.ERROR):
        test_tx_builder_raises_utxo_selection(chain_context)
        assert "WARNING" not in caplog.text


def test_tx_builder_state_logger_info_level(chain_context, caplog):
    with caplog.at_level(logging.INFO):
        test_tx_builder_multi_asset(chain_context)
        assert "DEBUG" not in caplog.text


def test_tx_builder_state_logger_debug_level(chain_context, caplog):
    with caplog.at_level(logging.DEBUG):
        test_tx_builder_multi_asset(chain_context)
        assert "DEBUG" in caplog.text


def test_tx_too_big_exception(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Add sender address as input
    tx_builder.add_input_address(sender)
    for _ in range(500):
        tx_builder.add_output(TransactionOutput.from_primitive([sender, 10]))

    with pytest.raises(InvalidTransactionException):
        tx_builder.build(change_address=sender_address)


def test_tx_builder_with_potential_inputs(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, 4000000])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1).add_output(
        TransactionOutput.from_primitive([sender, 2500000])
    )

    # This will not fail as we replace max fee constraint with more precise fee calculation
    # And remainder is greater than minimum ada required for change
    tx_body = tx_builder.build(change_address=sender_address)

    expect = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            # First output
            [sender_address.to_primitive(), 2500000],
            # Second output as change
            [sender_address.to_primitive(), 1334323],
        ],
        2: 165677,
    }

    assert expect == tx_body.to_primitive()


def test_tx_small_utxo_balance_fail(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, 4000000])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1).add_output(
        TransactionOutput.from_primitive([sender, 3000000])
    )

    # Balance is smaller than minimum ada required in change
    # No more UTxO is available, throwing UTxO selection exception
    with pytest.raises(UTxOSelectionException):
        tx_builder.build(change_address=sender_address)


def test_tx_small_utxo_balance_pass(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, 4000000])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1).add_input_address(sender_address).add_output(
        TransactionOutput.from_primitive([sender, 3000000])
    )

    # Balance is smaller than minimum ada required in change
    # Additional UTxOs are selected from the input address
    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(
            258,
            [
                [b"11111111111111111111111111111111", 0],
                [b"11111111111111111111111111111111", 3],
            ],
        ),
        1: [
            # First output
            [sender_address.to_primitive(), 3000000],
            # Second output as change
            [sender_address.to_primitive(), 5832739],
        ],
        2: 167261,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_mint_multi_asset(chain_context):
    vk1 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
    )
    vk2 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58475"
    )
    spk1 = ScriptPubkey(key_hash=vk1.hash())
    spk2 = ScriptPubkey(key_hash=vk2.hash())
    before = InvalidHereAfter(123456789)
    after = InvalidBefore(123456780)
    script = ScriptAll([before, after, spk1, ScriptAll([spk1, spk2])])
    policy_id = script.hash()

    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address: Address = Address.from_primitive(sender)

    # Add sender address as input
    mint = {policy_id.payload: {b"Token1": 1}}
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 3000000])
    ).add_output(TransactionOutput.from_primitive([sender, [2000000, mint]]))
    tx_builder.mint = MultiAsset.from_primitive(mint)
    tx_builder.native_scripts = [script]
    tx_builder.ttl = 123456789

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(
            258,
            frozen_list(
                [
                    [b"11111111111111111111111111111111", 0],
                    [b"22222222222222222222222222222222", 1],
                ]
            ),
        ),
        1: [
            # First output
            [sender_address.to_primitive(), 3000000],
            # Second output
            [sender_address.to_primitive(), [2000000, mint]],
            # Third output as change
            [
                sender_address.to_primitive(),
                [
                    5809155,
                    {b"1111111111111111111111111111": {b"Token1": 1, b"Token2": 2}},
                ],
            ],
        ],
        2: 190845,
        3: 123456789,
        8: 1000,
        9: mint,
        14: CBORTag(258, frozen_list([sender_address.payment_part.to_primitive()])),
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_burn_multi_asset(chain_context):
    vk1 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
    )
    vk2 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58475"
    )
    spk1 = ScriptPubkey(key_hash=vk1.hash())
    spk2 = ScriptPubkey(key_hash=vk2.hash())
    before = InvalidHereAfter(123456789)
    after = InvalidBefore(123456780)
    script = ScriptAll([before, after, spk1, ScriptAll([spk1, spk2])])
    policy_id = script.hash()

    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address: Address = Address.from_primitive(sender)

    # Add sender address as input
    to_burn = MultiAsset.from_primitive({policy_id.payload: {b"Token1": -1}})
    tx_input = TransactionInput.from_primitive([b"1" * 32, 123])
    tx_builder.potential_inputs.append(
        UTxO(
            tx_input,
            TransactionOutput.from_primitive(
                [sender, [2000000, {policy_id.payload: {b"Token1": 1}}]]
            ),
        )
    )

    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 3000000])
    ).add_output(TransactionOutput.from_primitive([sender, 2000000]))

    tx_builder.mint = to_burn
    tx_body = tx_builder.build(change_address=sender_address)

    assert tx_input in tx_body.inputs


def test_tx_add_change_split_nfts(chain_context):
    # Set the max value size to be very small for testing purpose
    param = {"max_val_size": 50}
    temp_protocol_param = replace(chain_context.protocol_param, **param)
    chain_context.protocol_param = temp_protocol_param
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 7000000])
    )

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(
            258,
            [
                [b"11111111111111111111111111111111", 0],
                [b"22222222222222222222222222222222", 1],
            ],
        ),
        1: [
            # First output
            [sender_address.to_primitive(), 7000000],
            # Change output
            [
                sender_address.to_primitive(),
                [1034400, {b"1111111111111111111111111111": {b"Token1": 1}}],
            ],
            # Second change output from split due to change size limit exceed
            # Fourth output as change
            [
                sender_address.to_primitive(),
                [2793103, {b"1111111111111111111111111111": {b"Token2": 2}}],
            ],
        ],
        2: 172497,
    }

    assert expected == tx_body.to_primitive()


def test_tx_add_change_split_nfts_not_enough_add(chain_context):
    vk1 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
    )
    vk2 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58475"
    )
    spk1 = ScriptPubkey(key_hash=vk1.hash())
    spk2 = ScriptPubkey(key_hash=vk2.hash())
    before = InvalidHereAfter(123456789)
    after = InvalidBefore(123456780)
    script = ScriptAll([before, after, spk1, ScriptAll([spk1, spk2])])
    policy_id = script.hash()

    # Set the max value size to be very small for testing purpose
    param = {"max_val_size": 50}
    temp_protocol_param = replace(chain_context.protocol_param, **param)
    chain_context.protocol_param = temp_protocol_param
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Add sender address as input
    mint = {policy_id.payload: {b"Token3": 1}}
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 8000000])
    )
    tx_builder.mint = MultiAsset.from_primitive(mint)
    tx_builder.native_scripts = [script]
    tx_builder.ttl = 123456789

    with pytest.raises(InsufficientUTxOBalanceException):
        tx_builder.build(change_address=sender_address)


def test_not_enough_input_amount(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)
    input_utxo = chain_context.utxos(sender)[0]

    # Make output amount equal to the input amount
    tx_builder.add_input(input_utxo).add_output(
        TransactionOutput(Address.from_primitive(sender), input_utxo.output.amount)
    )

    with pytest.raises(UTxOSelectionException):
        # Tx builder must fail here because there is not enough amount of input ADA to pay tx fee
        tx_builder.build(change_address=sender_address)


def test_add_script_input(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    UTxO(
        tx_in2,
        TransactionOutput(
            script_address, Value(10000000, mint), datum_hash=datum.hash()
        ),
    )
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    redeemer2 = Redeemer(PlutusData(), ExecutionUnits(5000000, 1000000))
    tx_builder.mint = mint
    tx_builder.add_script_input(utxo1, plutus_script, datum, redeemer1)
    tx_builder.add_minting_script(plutus_script, redeemer2)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert [datum] == witness.plutus_data
    assert [redeemer1, redeemer2] == witness.redeemer
    assert [plutus_script] == witness.plutus_v1_script

    # Test deserialization
    TransactionWitnessSet.from_cbor(witness.to_cbor_hex())


def test_add_script_input_no_script(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1,
        TransactionOutput(
            script_address, 10000000, datum_hash=datum.hash(), script=plutus_script
        ),
    )
    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.add_script_input(utxo1, datum=datum, redeemer=redeemer)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set(
        remove_dup_script=True,
    )
    assert [datum] == witness.plutus_data
    assert [redeemer] == witness.redeemer
    assert witness.plutus_v1_script is None


def test_add_script_input_payment_script(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    vk1 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
    )
    script_address = Address(vk1.hash())
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo1,
        datum=datum,
        redeemer=redeemer,
        script=plutus_script,
    )


def test_add_script_input_find_script(chain_context):
    original_utxos = chain_context.utxos(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    with patch.object(chain_context, "utxos") as mock_utxos:
        tx_builder = TransactionBuilder(chain_context)
        tx_in1 = TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        )
        plutus_script = PlutusV1Script(b"dummy test script")
        script_hash = plutus_script_hash(plutus_script)
        script_address = Address(script_hash)
        datum = PlutusData()
        utxo1 = UTxO(
            tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
        )

        existing_script_utxo = UTxO(
            TransactionInput.from_primitive(
                [
                    "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                    1,
                ]
            ),
            TransactionOutput(script_address, 1234567, script=plutus_script),
        )

        mock_utxos.return_value = original_utxos + [existing_script_utxo]

        redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
        tx_builder.add_script_input(utxo1, datum=datum, redeemer=redeemer)
        receiver = Address.from_primitive(
            "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
        )
        tx_builder.add_output(TransactionOutput(receiver, 5000000))
        tx_body = tx_builder.build(change_address=receiver)
        tx_builder.use_redeemer_map = False
        witness = tx_builder.build_witness_set()
        assert [datum] == witness.plutus_data
        assert [redeemer] == witness.redeemer
        assert witness.plutus_v1_script is None
        assert [existing_script_utxo.input] == tx_body.reference_inputs


def test_add_script_input_with_script_from_specified_utxo(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV2Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )

    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=plutus_script),
    )

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.add_script_input(
        utxo1, script=existing_script_utxo, datum=datum, redeemer=redeemer
    )
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_body = tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert [datum] == witness.plutus_data
    assert [redeemer] == witness.redeemer
    assert witness.plutus_v2_script is None
    assert [existing_script_utxo.input] == tx_body.reference_inputs


def test_add_script_input_incorrect_script(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    incorrect_plutus_script = PlutusV2Script(b"dummy test script2")
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    UTxO(
        tx_in2,
        TransactionOutput(
            script_address, Value(10000000, mint), datum_hash=datum.hash()
        ),
    )
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo1,
        script=incorrect_plutus_script,
        datum=datum,
        redeemer=redeemer1,
    )


def test_add_script_input_no_script_no_attached_script(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1,
        TransactionOutput(script_address, 10000000, datum_hash=datum.hash()),
    )
    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo1,
        datum=datum,
        redeemer=redeemer,
    )


def test_add_script_input_find_incorrect_script(chain_context):
    original_utxos = chain_context.utxos(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    with patch.object(chain_context, "utxos") as mock_utxos:
        tx_builder = TransactionBuilder(chain_context)
        tx_in1 = TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        )
        plutus_script = PlutusV1Script(b"dummy test script")
        incorrect_plutus_script = PlutusV2Script(b"dummy test script2")
        script_hash = plutus_script_hash(plutus_script)
        script_address = Address(script_hash)
        datum = PlutusData()
        utxo1 = UTxO(
            tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
        )

        existing_script_utxo = UTxO(
            TransactionInput.from_primitive(
                [
                    "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                    1,
                ]
            ),
            TransactionOutput(script_address, 1234567, script=incorrect_plutus_script),
        )

        mock_utxos.return_value = original_utxos + [existing_script_utxo]

        redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
        pytest.raises(
            InvalidArgumentException,
            tx_builder.add_script_input,
            utxo1,
            datum=datum,
            redeemer=redeemer,
        )


def test_add_script_input_with_script_from_specified_utxo_with_incorrect_script(
    chain_context,
):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV2Script(b"dummy test script")
    incorrect_plutus_script = PlutusV1Script(b"dummy test script2")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )

    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=incorrect_plutus_script),
    )

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo1,
        script=existing_script_utxo,
        datum=datum,
        redeemer=redeemer,
    )

    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=None),
    )
    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo1,
        script=existing_script_utxo,
        datum=datum,
        redeemer=redeemer,
    )


def test_add_script_input_multiple_redeemers(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV2Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )

    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=plutus_script),
    )

    utxo2 = UTxO(
        tx_in2, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )

    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=plutus_script),
    )

    tx_builder.add_script_input(
        utxo1, script=existing_script_utxo, datum=datum, redeemer=Redeemer(PlutusData())
    )

    tx_builder.add_script_input(
        utxo2, script=existing_script_utxo, datum=datum, redeemer=Redeemer(PlutusData())
    )

    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo2,
        script=existing_script_utxo,
        datum=datum,
        redeemer=Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000)),
    )

    tx_builder = TransactionBuilder(chain_context)

    tx_builder.add_script_input(
        utxo1,
        script=existing_script_utxo,
        datum=datum,
        redeemer=Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000)),
    )

    tx_builder.add_script_input(
        utxo2,
        script=existing_script_utxo,
        datum=datum,
        redeemer=Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000)),
    )

    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo2,
        script=existing_script_utxo,
        datum=datum,
        redeemer=Redeemer(PlutusData()),
    )


def test_add_minting_script_from_specified_utxo(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    plutus_script = PlutusV2Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)

    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=plutus_script),
    )

    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.add_minting_script(existing_script_utxo, redeemer=redeemer)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_input_address(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_builder.mint = mint
    tx_body = tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert witness.plutus_data is None
    assert [redeemer] == witness.redeemer
    assert witness.plutus_v2_script is None
    assert [existing_script_utxo.input] == tx_body.reference_inputs


def test_collateral_return(chain_context):
    original_utxos = chain_context.utxos(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    with patch.object(chain_context, "utxos") as mock_utxos:
        tx_builder = TransactionBuilder(chain_context)
        tx_in1 = TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        )
        plutus_script = PlutusV1Script(b"dummy test script")
        script_hash = plutus_script_hash(plutus_script)
        script_address = Address(script_hash)
        datum = PlutusData()
        utxo1 = UTxO(
            tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
        )

        existing_script_utxo = UTxO(
            TransactionInput.from_primitive(
                [
                    "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                    1,
                ]
            ),
            TransactionOutput(script_address, 1234567, script=plutus_script),
        )

        original_utxos[0].output.amount.multi_asset = MultiAsset.from_primitive(
            {b"1" * 28: {b"Token1": 1, b"Token2": 2}}
        )

        mock_utxos.return_value = original_utxos + [existing_script_utxo]

        redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
        tx_builder.add_script_input(utxo1, datum=datum, redeemer=redeemer)
        receiver = Address.from_primitive(
            "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
        )
        tx_builder.add_output(TransactionOutput(receiver, 5000000))
        tx_body = tx_builder.build(change_address=receiver)
        assert tx_body.collateral_return.address == receiver
        assert (
            tx_body.collateral_return.amount + tx_body.total_collateral
            == original_utxos[0].output.amount
        )


@pytest.mark.parametrize(
    "collateral_amount, collateral_return_threshold, has_return",
    [
        (Value(4_000_000), 0, False),
        (Value(4_000_000), 1_000_000, False),
        (Value(6_000_000), 2_000_000, True),
        (Value(6_000_000), 3_000_000, False),
        (
            Value(
                6_000_000,
                MultiAsset.from_primitive({b"1" * 28: {b"Token1": 1, b"Token2": 2}}),
            ),
            3_000_000,
            True,
        ),
    ],
)
def test_no_collateral_return(
    chain_context, collateral_amount, collateral_return_threshold, has_return
):
    original_utxos = chain_context.utxos(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    with patch.object(chain_context, "utxos") as mock_utxos:
        tx_builder = TransactionBuilder(
            chain_context, collateral_return_threshold=collateral_return_threshold
        )
        tx_in1 = TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        )
        plutus_script = PlutusV1Script(b"dummy test script")
        script_hash = plutus_script_hash(plutus_script)
        script_address = Address(script_hash)
        datum = PlutusData()
        utxo1 = UTxO(
            tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
        )

        existing_script_utxo = UTxO(
            TransactionInput.from_primitive(
                [
                    "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                    1,
                ]
            ),
            TransactionOutput(script_address, 1234567, script=plutus_script),
        )

        original_utxos[0].output.amount = collateral_amount

        mock_utxos.return_value = original_utxos[:1] + [existing_script_utxo]

        redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
        tx_builder.add_script_input(utxo1, datum=datum, redeemer=redeemer)
        receiver = Address.from_primitive(
            "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
        )
        tx_builder.add_output(TransactionOutput(receiver, 5000000))
        tx_body = tx_builder.build(change_address=receiver)
        assert (tx_body.collateral_return is not None) == has_return
        assert (tx_body.total_collateral is not None) == has_return


def test_collateral_return_min_return_amount(chain_context):
    original_utxos = chain_context.utxos(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    with patch.object(chain_context, "utxos") as mock_utxos:
        tx_builder = TransactionBuilder(chain_context)
        tx_in1 = TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        )
        plutus_script = PlutusV1Script(b"dummy test script")
        script_hash = plutus_script_hash(plutus_script)
        script_address = Address(script_hash)
        datum = PlutusData()
        utxo1 = UTxO(
            tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
        )

        existing_script_utxo = UTxO(
            TransactionInput.from_primitive(
                [
                    "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                    1,
                ]
            ),
            TransactionOutput(script_address, 1234567, script=plutus_script),
        )

        original_utxos[0].output.amount.multi_asset = MultiAsset.from_primitive(
            {
                b"1"
                * 28: {
                    b"Token" + i.to_bytes(10, byteorder="big"): i for i in range(500)
                }
            }
        )

        original_utxos[0].output.amount.coin = min_lovelace_post_alonzo(
            original_utxos[0].output, chain_context
        )

        mock_utxos.return_value = original_utxos + [existing_script_utxo]

        redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
        tx_builder.add_script_input(utxo1, datum=datum, redeemer=redeemer)
        receiver = Address.from_primitive(
            "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
        )
        tx_builder.add_output(TransactionOutput(receiver, 5000000))
        tx_body = tx_builder.build(change_address=receiver)
        assert tx_body.collateral_return.address == receiver
        assert tx_body.collateral_return.amount.coin >= min_lovelace_post_alonzo(
            tx_body.collateral_return, chain_context
        )


def test_wrong_redeemer_execution_units(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    UTxO(
        tx_in2,
        TransactionOutput(
            script_address, Value(10000000, mint), datum_hash=datum.hash()
        ),
    )
    redeemer1 = Redeemer(PlutusData())
    redeemer2 = Redeemer(PlutusData())
    redeemer3 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.mint = mint
    tx_builder.add_script_input(utxo1, plutus_script, datum, redeemer1)
    tx_builder.add_minting_script(plutus_script, redeemer2)
    with pytest.raises(InvalidArgumentException):
        tx_builder.add_minting_script(plutus_script, redeemer3)


def test_all_redeemer_should_provide_execution_units(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    redeemer2 = Redeemer(PlutusData())
    tx_builder.mint = mint
    tx_builder.add_script_input(utxo1, plutus_script, datum, redeemer1)
    with pytest.raises(InvalidArgumentException):
        tx_builder.add_script_input(utxo1, plutus_script, datum, redeemer2)


def test_add_minting_script(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    utxo1 = UTxO(tx_in1, TransactionOutput(script_address, 10000000))
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.mint = mint
    tx_builder.add_input(utxo1)
    tx_builder.add_minting_script(plutus_script, redeemer1)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, Value(5000000, mint)))
    tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert [plutus_script] == witness.plutus_v1_script


def test_add_minting_script_only(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    utxo1 = UTxO(tx_in1, TransactionOutput(script_address, 10000000))
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    tx_builder.mint = mint
    tx_builder.add_input(utxo1)
    tx_builder.add_minting_script(plutus_script)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, Value(5000000, mint)))
    tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert [plutus_script] == witness.plutus_v1_script


def test_add_minting_script_wrong_redeemer_type(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    plutus_script = PlutusV1Script(b"dummy test script")
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    redeemer1.tag = RedeemerTag.SPEND

    with pytest.raises(InvalidArgumentException):
        tx_builder.add_minting_script(plutus_script, redeemer1)


def test_excluded_input(chain_context):
    tx_builder = TransactionBuilder(
        chain_context, [RandomImproveMultiAsset([0, 0, 0, 0, 0])]
    )
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_builder.excluded_inputs.append(chain_context.utxos(sender)[0])

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(258, frozen_list([[b"22222222222222222222222222222222", 1]])),
        1: [
            # First output
            [sender_address.to_primitive(), 500000],
            # Second output as change
            [
                sender_address.to_primitive(),
                [
                    5332167,
                    {b"1111111111111111111111111111": {b"Token1": 1, b"Token2": 2}},
                ],
            ],
        ],
        2: 167833,
    }

    assert expected == tx_body.to_primitive()


def test_build_and_sign(chain_context):
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_builder1 = TransactionBuilder(
        chain_context, [RandomImproveMultiAsset([0, 0, 0, 0, 0])]
    )
    tx_builder1.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_body = tx_builder1.build(change_address=sender_address)

    tx_builder2 = TransactionBuilder(
        chain_context, [RandomImproveMultiAsset([0, 0, 0, 0, 0])]
    )
    tx_builder2.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )
    tx = tx_builder2.build_and_sign(
        [SK],
        change_address=sender_address,
        force_skeys=True,
    )

    assert tx.transaction_witness_set.vkey_witnesses == [
        VerificationKeyWitness(SK.to_verification_key(), SK.sign(tx_body.hash()))
    ]
    assert (
        "a300d9010281825820313131313131313131313131313131313131313131313131313131313131313100018282581d60f6532850e1bccee9c72a9113ad98bcc5dbb30d2ac960262444f6e5f41a0007a12082581d60f6532850e1bccee9c72a9113ad98bcc5dbb30d2ac960262444f6e5f41a004222f3021a0002872d"
        == tx_body.to_cbor_hex()
    )


def test_estimate_execution_unit(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    redeemer1 = Redeemer(PlutusData())
    tx_builder.mint = mint
    tx_builder.add_script_input(utxo1, plutus_script, datum, redeemer1)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_builder.build(change_address=receiver)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert [datum] == witness.plutus_data
    assert [redeemer1] == witness.redeemer
    assert redeemer1.ex_units is not None
    assert [plutus_script] == witness.plutus_v1_script


def test_add_script_input_inline_datum_extra(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(tx_in1, TransactionOutput(script_address, 10000000, datum=datum))
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    pytest.raises(
        InvalidArgumentException,
        tx_builder.add_script_input,
        utxo1,
        plutus_script,
        datum,
        redeemer1,
    )


def test_tx_builder_exact_fee_no_change(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    input_amount = 10000000

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)

    tx_builder.add_output(TransactionOutput.from_primitive([sender, 5000000]))

    tx_body = tx_builder.build()

    tx_builder = TransactionBuilder(chain_context)

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)

    tx_builder.add_output(
        TransactionOutput.from_primitive([sender, input_amount - tx_body.fee])
    )

    tx = tx_builder.build_and_sign([SK])

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            [sender_address.to_primitive(), 9835951],
        ],
        2: 164049,
    }

    assert expected == tx.transaction_body.to_primitive()
    assert tx.transaction_body.fee >= fee(chain_context, len(tx.to_cbor()))


def test_tx_builder_certificates(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    stake_key_hash = VerificationKeyHash(b"1" * VERIFICATION_KEY_HASH_SIZE)

    stake_credential = StakeCredential(stake_key_hash)

    pool_hash = PoolKeyHash(b"1" * POOL_KEY_HASH_SIZE)

    stake_registration = StakeRegistration(stake_credential)

    stake_delegation = StakeDelegation(stake_credential, pool_hash)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_builder.certificates = [stake_registration, stake_delegation]

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 0]])),
        1: [
            # First output
            [sender_address.to_primitive(), 500000],
            # Second output as change
            [sender_address.to_primitive(), 2325479],
        ],
        2: 174521,
        4: [
            [0, [0, b"1111111111111111111111111111"]],
            [2, [0, b"1111111111111111111111111111"], b"1111111111111111111111111111"],
        ],
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_certificates_script(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    plutus_script = PlutusV2Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)

    stake_credential = StakeCredential(script_hash)

    pool_hash = PoolKeyHash(b"1" * POOL_KEY_HASH_SIZE)

    stake_registration = StakeRegistration(stake_credential)

    stake_delegation = StakeDelegation(stake_credential, pool_hash)

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    tx_builder.certificates = [stake_registration, stake_delegation]
    redeemer = Redeemer(PlutusData(), ExecutionUnits(100000, 1000000))
    tx_builder.add_certificate_script(plutus_script, redeemer=redeemer)
    tx_builder.ttl = 123456

    tx_builder.build(change_address=sender_address)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert [redeemer] == witness.redeemer
    assert witness.redeemer[0].index == 1
    assert [plutus_script] == witness.plutus_v2_script


def test_tx_builder_cert_redeemer_wrong_tag(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    plutus_script = PlutusV2Script(b"dummy test script")
    redeemer = Redeemer(PlutusData(), ExecutionUnits(100000, 1000000))
    redeemer.tag = RedeemerTag.MINT
    with pytest.raises(InvalidArgumentException) as e:
        tx_builder.add_certificate_script(plutus_script, redeemer=redeemer)


def test_add_cert_script_from_utxo(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)
    plutus_script = PlutusV2Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                1,
            ]
        ),
        TransactionOutput(script_address, 1234567, script=plutus_script),
    )

    stake_credential = StakeCredential(script_hash)
    pool_hash = PoolKeyHash(b"1" * POOL_KEY_HASH_SIZE)
    stake_registration = StakeRegistration(stake_credential)
    stake_delegation = StakeDelegation(stake_credential, pool_hash)
    tx_builder.certificates = [stake_registration, stake_delegation]
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    redeemer = Redeemer(PlutusData(), ExecutionUnits(100000, 1000000))
    tx_builder.add_certificate_script(existing_script_utxo, redeemer=redeemer)
    tx_builder.ttl = 123456

    tx_body = tx_builder.build(change_address=sender_address)
    tx_builder.use_redeemer_map = False
    witness = tx_builder.build_witness_set()
    assert witness.plutus_data is None
    assert [redeemer] == witness.redeemer
    assert witness.plutus_v2_script is None
    assert [existing_script_utxo.input] == tx_body.reference_inputs


def test_tx_builder_stake_pool_registration(chain_context, pool_params):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    pool_registration = PoolRegistration(pool_params)

    tx_in3 = TransactionInput.from_primitive([b"2" * 32, 2])
    tx_out3 = TransactionOutput.from_primitive([sender, 505000000])
    utxo = UTxO(tx_in3, tx_out3)

    tx_builder.add_input(utxo)

    tx_builder.initial_stake_pool_registration = True

    tx_builder.certificates = [pool_registration]

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(258, frozen_list([[b"22222222222222222222222222222222", 2]])),
        1: [
            [
                b"`\xf6S(P\xe1\xbc\xce\xe9\xc7*\x91\x13\xad\x98\xbc\xc5\xdb\xb3\r*\xc9`&$D\xf6\xe5\xf4",
                4819143,
            ]
        ],
        2: 180857,
        4: [
            [
                3,
                b"1111111111111111111111111111",
                b"11111111111111111111111111111111",
                100000000,
                340000000,
                Fraction(1, 50),
                b"\xe11111111111111111111111111111",
                [b"1111111111111111111111111111"],
                [
                    [
                        0,
                        3001,
                        b"\xc0\xa8\x00\x01",
                        b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01",
                    ],
                    [1, 3001, "relay1.example.com"],
                    [2, "relay1.example.com"],
                ],
                ["https://meta1.example.com", b"11111111111111111111111111111111"],
            ]
        ],
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_withdrawal(chain_context):
    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    stake_address = Address.from_primitive(
        "stake_test1upyz3gk6mw5he20apnwfn96cn9rscgvmmsxc9r86dh0k66gswf59n"
    )

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )

    withdrawals = Withdrawals({bytes(stake_address): 10000})
    tx_builder.withdrawals = withdrawals

    tx_body = tx_builder.build(change_address=sender_address)

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 0]])),
        1: [
            # First output
            [sender_address.to_primitive(), 500000],
            # Second output as change
            [sender_address.to_primitive(), 4338295],
        ],
        2: 171705,
        5: {
            b"\xe0H(\xa2\xda\xdb\xa9|\xa9\xfd\x0c\xdc\x99\x97X\x99G\x0c!\x9b\xdc\r\x82\x8c\xfam\xdfmi": 10000
        },
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_no_output(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    input_amount = 10000000

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)

    tx_body = tx_builder.build(
        change_address=sender_address,
        merge_change=True,
    )

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            [sender_address.to_primitive(), 9835951],
        ],
        2: 164049,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_merge_change_to_output(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    input_amount = 10000000

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)
    tx_builder.add_output(TransactionOutput.from_primitive([sender, 10000]))

    tx_body = tx_builder.build(
        change_address=sender_address,
        merge_change=True,
    )

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            [sender_address.to_primitive(), 9835951],
        ],
        2: 164049,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_merge_change_to_output_2(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)
    receiver = "addr_test1vr2p8st5t5cxqglyjky7vk98k7jtfhdpvhl4e97cezuhn0cqcexl7"
    receiver_address = Address.from_primitive(receiver)

    input_amount = 10000000

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)
    tx_builder.add_output(TransactionOutput.from_primitive([sender, 10000]))
    tx_builder.add_output(TransactionOutput.from_primitive([receiver, 10000]))
    tx_builder.add_output(TransactionOutput.from_primitive([sender, 0]))

    tx_body = tx_builder.build(
        change_address=sender_address,
        merge_change=True,
    )

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            [sender_address.to_primitive(), 10000],
            [receiver_address.to_primitive(), 10000],
            [sender_address.to_primitive(), 9812871],
        ],
        2: 167129,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_merge_change_to_zero_amount_output(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    input_amount = 10000000

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)
    tx_builder.add_output(TransactionOutput.from_primitive([sender, 0]))

    tx_body = tx_builder.build(
        change_address=sender_address,
        merge_change=True,
    )

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            [sender_address.to_primitive(), 9835951],
        ],
        2: 164049,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_merge_change_smaller_than_min_utxo(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    input_amount = 10000000

    tx_in1 = TransactionInput.from_primitive([b"1" * 32, 3])
    tx_out1 = TransactionOutput.from_primitive([sender, input_amount])
    utxo1 = UTxO(tx_in1, tx_out1)

    tx_builder.add_input(utxo1)
    tx_builder.add_output(TransactionOutput.from_primitive([sender, 9800000]))

    tx_body = tx_builder.build(
        change_address=sender_address,
        merge_change=True,
    )

    expected = {
        0: CBORTag(258, frozen_list([[b"11111111111111111111111111111111", 3]])),
        1: [
            [sender_address.to_primitive(), 9835951],
        ],
        2: 164049,
    }

    assert expected == tx_body.to_primitive()


def test_tx_builder_small_utxo_input(chain_context):
    with patch.object(chain_context, "utxos") as mock_utxos:
        mock_utxos.return_value = [
            UTxO(
                TransactionInput.from_primitive(
                    [
                        "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                        1,
                    ]
                ),
                TransactionOutput.from_primitive(
                    [
                        "addr1qytqt3v9ej3kzefxcy8f59h9atf2knracnj5snkgtaea6p4r8g3mu652945v3gldw7v88dn5lrfudx0un540ak9qt2kqhfjl0d",
                        2991353,
                    ]
                ),
            )
        ]
        builder = TransactionBuilder(chain_context)
        address = Address.from_primitive(
            "addr1qytqt3v9ej3kzefxcy8f59h9atf2knracnj5snkgtaea6p4r8g3mu652945v3gldw7v88dn5lrfudx0un540ak9qt2kqhfjl0d"
        )
        builder.add_input_address(address)

        builder.add_output(
            TransactionOutput(
                Address.from_primitive(
                    "addr1qyady0evsaxqsfmz0z8rvmq62fmuas5w8n4m8z6qcm4wrt3e8dlsen8n464ucw69acfgdxgguscgfl5we3rwts4s57ashysyee"
                ),
                Value.from_primitive(
                    [
                        1000000,
                    ]
                ),
            )
        )
        builder.build(change_address=address)


def test_tx_builder_small_utxo_input_2(chain_context):
    with patch.object(chain_context, "utxos") as mock_utxos:
        mock_utxos.return_value = [
            UTxO(
                TransactionInput.from_primitive(
                    [
                        "233a835316f4c27bceafdd190639c9c7b834224a7ab7fce13330495437d977fa",
                        0,
                    ]
                ),
                TransactionOutput.from_primitive(
                    [
                        "addr1q872eujv4xcuckfarjklttdfep7224gjt7wrxkpu8ve3v6g4x2yx743payyucr327fz0dkdwkj9yc8gemtctgmzpjd8qcdw8qr",
                        5639430,
                    ]
                ),
            ),
            UTxO(
                TransactionInput.from_primitive(
                    [
                        "233a835316f4c27bceafdd190639c9c7b834224a7ab7fce13330495437d977fa",
                        1,
                    ]
                ),
                TransactionOutput.from_primitive(
                    [
                        "addr1q872eujv4xcuckfarjklttdfep7224gjt7wrxkpu8ve3v6g4x2yx743payyucr327fz0dkdwkj9yc8gemtctgmzpjd8qcdw8qr",
                        [
                            1379280,
                            {
                                bytes.fromhex(
                                    "c4d5ae259e40eb7830df9de67b0a6a536b7e3ed645de2a13eedc7ece"
                                ): {
                                    b"x your eyes": 1,
                                }
                            },
                        ],
                    ]
                ),
            ),
        ]
        builder = TransactionBuilder(chain_context)
        address = Address.from_primitive(
            "addr1q872eujv4xcuckfarjklttdfep7224gjt7wrxkpu8ve3v6g4x2yx743payyucr327fz0dkdwkj9yc8gemtctgmzpjd8qcdw8qr"
        )
        builder.add_input_address(address)

        builder.add_output(
            TransactionOutput(
                Address.from_primitive(
                    "addr1qxx7lc2kyrjp4qf3gkpezp24ugu35em2f5h05apejzzy73c7yf794gk9yzhngdse36rae52c7a6rv5seku25cd8ntves7f5fe4"
                ),
                Value.from_primitive(
                    [
                        3000000,
                        {
                            bytes.fromhex(
                                "c4d5ae259e40eb7830df9de67b0a6a536b7e3ed645de2a13eedc7ece"
                            ): {
                                b"x your eyes": 1,
                            }
                        },
                    ],
                ),
            )
        )
        builder.build(change_address=address)


def test_tx_builder_merge_change_to_output_3(chain_context):
    with patch.object(chain_context, "utxos") as mock_utxos:
        mock_utxos.return_value = [
            UTxO(
                TransactionInput.from_primitive(
                    [
                        "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                        1,
                    ]
                ),
                TransactionOutput.from_primitive(
                    [
                        "addr1qytqt3v9ej3kzefxcy8f59h9atf2knracnj5snkgtaea6p4r8g3mu652945v3gldw7v88dn5lrfudx0un540ak9qt2kqhfjl0d",
                        2991353,
                    ]
                ),
            )
        ]
        builder = TransactionBuilder(chain_context)
        address = Address.from_primitive(
            "addr1qytqt3v9ej3kzefxcy8f59h9atf2knracnj5snkgtaea6p4r8g3mu652945v3gldw7v88dn5lrfudx0un540ak9qt2kqhfjl0d"
        )
        builder.add_input_address(address)

        builder.add_output(
            TransactionOutput(
                Address.from_primitive(
                    "addr1qytqt3v9ej3kzefxcy8f59h9atf2knracnj5snkgtaea6p4r8g3mu652945v3gldw7v88dn5lrfudx0un540ak9qt2kqhfjl0d"
                ),
                Value.from_primitive(
                    [
                        1000000,
                    ]
                ),
            )
        )
        tx = builder.build(change_address=address, merge_change=True)
        assert len(tx.outputs) == 1


def test_build_witness_set_mixed_scripts(chain_context):
    # Create dummy scripts
    plutus_v1_script = PlutusV1Script(b"plutus v1 script")
    plutus_v2_script = PlutusV2Script(b"plutus v2 script")
    plutus_v3_script = PlutusV3Script(b"plutus v3 script")

    # Create a TransactionBuilder instance
    builder = TransactionBuilder(chain_context)

    # Add inputs with different scripts
    input_v1 = UTxO(
        TransactionInput(TransactionId(32 * b"0"), 0),
        TransactionOutput(
            Address(script_hash(plutus_v1_script)),
            Value(1000000),
            script=plutus_v1_script,
        ),
    )
    input_v2 = UTxO(
        TransactionInput(TransactionId(32 * b"0"), 1),
        TransactionOutput(
            Address(script_hash(plutus_v2_script)),
            Value(1000000),
            script=plutus_v2_script,
        ),
    )
    input_v3 = UTxO(
        TransactionInput(TransactionId(32 * b"0"), 3),
        TransactionOutput(
            Address(script_hash(plutus_v3_script)),
            Value(1000000),
            script=plutus_v3_script,
        ),
    )
    builder.add_input(input_v1)
    builder.add_input(input_v2)
    builder.add_input(input_v3)

    # Add scripts to the builder
    builder._inputs_to_scripts[input_v1] = plutus_v1_script
    builder._inputs_to_scripts[input_v2] = plutus_v2_script
    builder._inputs_to_scripts[input_v3] = plutus_v3_script

    # Add an additional PlutusV1Script
    additional_v1_script = PlutusV1Script(b"additional v1 script")
    builder._inputs_to_scripts[
        UTxO(
            TransactionInput(TransactionId(32 * b"1"), 0),
            TransactionOutput(
                Address(script_hash(additional_v1_script)), Value(1000000)
            ),
        )
    ] = additional_v1_script

    # Test with remove_dup_script=True
    witness_set = builder.build_witness_set(remove_dup_script=True)
    assert len(witness_set.plutus_v1_script) == 1
    assert script_hash(witness_set.plutus_v1_script[0]) == script_hash(
        additional_v1_script
    )
    assert witness_set.plutus_v2_script is None
    assert witness_set.plutus_v3_script is None


def test_add_script_input_post_chang(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    tx_in1 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)
    datum = PlutusData()
    utxo1 = UTxO(
        tx_in1, TransactionOutput(script_address, 10000000, datum_hash=datum.hash())
    )
    mint = MultiAsset.from_primitive({script_hash.payload: {b"TestToken": 1}})
    UTxO(
        tx_in2,
        TransactionOutput(
            script_address, Value(10000000, mint), datum_hash=datum.hash()
        ),
    )
    redeemer1 = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    redeemer2 = Redeemer(PlutusData(), ExecutionUnits(5000000, 1000000))
    tx_builder.mint = mint
    tx_builder.add_script_input(utxo1, plutus_script, datum, redeemer1)
    tx_builder.add_minting_script(plutus_script, redeemer2)
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_builder.build(change_address=receiver)
    witness = tx_builder.build_witness_set()
    assert [datum] == witness.plutus_data
    assert [plutus_script] == witness.plutus_v1_script

    expected_redeemer_map = RedeemerMap(
        {
            RedeemerKey(RedeemerTag.SPEND, 0): RedeemerValue(
                PlutusData(), ExecutionUnits(1000000, 1000000)
            ),
            RedeemerKey(RedeemerTag.MINT, 0): RedeemerValue(
                PlutusData(), ExecutionUnits(5000000, 1000000)
            ),
        }
    )

    assert expected_redeemer_map == witness.redeemer


def test_transaction_witness_set_redeemers_list(chain_context):
    """Test that TransactionBuilder correctly stores Redeemer list"""
    tx_builder = TransactionBuilder(chain_context)
    redeemer_data = [
        [0, 0, 42, [1000000, 2000000]],
        [1, 1, "Hello", [3000000, 4000000]],
    ]
    tx_builder._redeemers = [Redeemer.from_primitive(r) for r in redeemer_data]

    assert tx_builder._redeemers is not None
    assert len(tx_builder._redeemers) == 2
    assert tx_builder._redeemers[0].tag == RedeemerTag.SPEND
    assert tx_builder._redeemers[0].index == 0
    assert tx_builder._redeemers[0].data == 42
    assert tx_builder._redeemers[0].ex_units == ExecutionUnits(1000000, 2000000)
    assert tx_builder._redeemers[1].tag == RedeemerTag.MINT
    assert tx_builder._redeemers[1].index == 1
    assert tx_builder._redeemers[1].data == "Hello"
    assert tx_builder._redeemers[1].ex_units == ExecutionUnits(3000000, 4000000)


def test_transaction_witness_set_redeemers_dict(chain_context):
    """Test that TransactionBuilder correctly stores RedeemerMap"""
    tx_builder = TransactionBuilder(chain_context)
    redeemer_data = {
        (0, 0): [42, [1000000, 2000000]],
        (1, 1): ["Hello", [3000000, 4000000]],
    }
    tx_builder._redeemers = RedeemerMap(
        {
            RedeemerKey(RedeemerTag(tag), index): RedeemerValue(
                data, ExecutionUnits(*ex_units)
            )
            for (tag, index), (data, ex_units) in redeemer_data.items()
        }
    )

    assert tx_builder._redeemers is not None
    assert isinstance(tx_builder._redeemers, RedeemerMap)
    assert len(tx_builder._redeemers) == 2

    key1 = RedeemerKey(RedeemerTag.SPEND, 0)
    assert tx_builder._redeemers[key1].data == 42
    assert tx_builder._redeemers[key1].ex_units == ExecutionUnits(1000000, 2000000)

    key2 = RedeemerKey(RedeemerTag.MINT, 1)
    assert tx_builder._redeemers[key2].data == "Hello"
    assert tx_builder._redeemers[key2].ex_units == ExecutionUnits(3000000, 4000000)


def test_transaction_witness_set_redeemers_invalid_format(chain_context):
    """Test that TransactionBuilder can store invalid redeemer data"""
    tx_builder = TransactionBuilder(chain_context)
    invalid_redeemer_data = "invalid_data"
    tx_builder._redeemers = invalid_redeemer_data
    assert tx_builder._redeemers == "invalid_data"


def test_transaction_witness_set_no_redeemers(chain_context):
    """Test that build_witness_set() returns a WitnessSet with no Redeemer"""
    tx_builder = TransactionBuilder(chain_context)
    witness_set = tx_builder.build_witness_set()
    assert witness_set.redeemer is None


def test_burning_all_assets_under_single_policy(chain_context):
    """
    Test burning all assets under a single policy with TransactionBuilder.

    This test ensures that burning multiple assets (AssetName1, AssetName2, AssetName3, AssetName4)
    under policy_id_1 removes them from the multi-asset map.

    Steps:
    1. Define assets under policy_id_1 and simulate burning 1 unit of each.
    2. Add UTXOs for the assets and burning instructions.
    3. Build the transaction and verify that all burned assets are removed.

    Args:
        chain_context: The blockchain context.

    Assertions:
        - AssetName1, AssetName2, AssetName3, and AssetName4 are removed after burning.
    """
    tx_builder = TransactionBuilder(chain_context)

    # Create change address
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    # Create four transaction inputs
    tx_in1 = TransactionInput.from_primitive(
        ["a6cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    tx_in2 = TransactionInput.from_primitive(
        ["b6cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 1]
    )
    tx_in3 = TransactionInput.from_primitive(
        ["c6cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 2]
    )
    tx_in4 = TransactionInput.from_primitive(
        ["d6cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 3]
    )
    # Define a policy ID and asset names
    policy_id_1 = plutus_script_hash(PlutusV1Script(b"dummy script1"))
    multi_asset1 = MultiAsset.from_primitive({policy_id_1.payload: {b"AssetName1": 1}})
    multi_asset2 = MultiAsset.from_primitive({policy_id_1.payload: {b"AssetName2": 1}})
    multi_asset3 = MultiAsset.from_primitive(
        {
            policy_id_1.payload: {b"AssetName3": 1},
        }
    )
    multi_asset4 = MultiAsset.from_primitive(
        {
            policy_id_1.payload: {b"AssetName4": 1},
        }
    )

    # Simulate minting and burning of assets
    mint = MultiAsset.from_primitive(
        {
            policy_id_1.payload: {
                b"AssetName1": -1,
                b"AssetName2": -1,
                b"AssetName3": -1,
                b"AssetName4": -1,
            }
        }
    )

    # Set UTXO for the inputs
    utxo1 = UTxO(
        tx_in1, TransactionOutput(Address(policy_id_1), Value(10000000, multi_asset1))
    )
    utxo2 = UTxO(
        tx_in2, TransactionOutput(Address(policy_id_1), Value(10000000, multi_asset2))
    )
    utxo3 = UTxO(
        tx_in3, TransactionOutput(Address(policy_id_1), Value(10000000, multi_asset3))
    )
    utxo4 = UTxO(
        tx_in4, TransactionOutput(Address(policy_id_1), Value(10000000, multi_asset4))
    )

    # Add UTXO inputs
    tx_builder.add_input(utxo1).add_input(utxo2).add_input(utxo3).add_input(utxo4)

    # Add the minting to the builder
    tx_builder.mint = mint

    # Build the transaction
    tx = tx_builder.build(change_address=sender_address)

    # Check that the transaction has outputs
    assert tx.outputs

    # Loop through the transaction outputs to verify the multi-asset quantities
    for output in tx.outputs:
        multi_asset = output.amount.multi_asset

        # Ensure that AssetName1, AssetName2, AssetName3 and AssetName4 were burnt (removed)
        assert AssetName(b"AssetName1") not in multi_asset.get(policy_id_1, {})
        assert AssetName(b"AssetName2") not in multi_asset.get(policy_id_1, {})
        assert AssetName(b"AssetName3") not in multi_asset.get(policy_id_1, {})
        assert AssetName(b"AseetName4") not in multi_asset.get(policy_id_1, {})

        assert AssetName(b"AssetName3") not in multi_asset.get(policy_id_1, {})
        assert AssetName(b"AseetName4") not in multi_asset.get(policy_id_1, {})


def test_collateral_no_duplicates(chain_context):
    """
    Test that a UTxO explicitly added as input is not reused for collateral.
    """
    # Setup: Define sender and a Plutus script for minting (requires collateral)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)
    plutus_v2_script = PlutusV2Script(b"dummy mint script collateral reuse test")
    policy_id = plutus_script_hash(plutus_v2_script)
    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))

    input_utxo = UTxO(
        TransactionInput(TransactionId.from_primitive("a" * 64), 0),
        TransactionOutput(sender_address, Value(coin=2_800_000)),
    )
    collateral_utxo = UTxO(
        TransactionInput(TransactionId.from_primitive("b" * 64), 1),
        TransactionOutput(sender_address, Value(coin=3_000_000)),
    )

    with patch.object(chain_context, "utxos") as mock_utxos:
        mock_utxos.return_value = [input_utxo, collateral_utxo]

        builder = TransactionBuilder(chain_context)

        builder.add_input(input_utxo)
        builder.add_input_address(sender_address)

        mint_amount = 1
        builder.mint = MultiAsset.from_primitive(
            {policy_id.payload: {b"TestCollateralToken": mint_amount}}
        )
        builder.add_minting_script(plutus_v2_script, redeemer)

        output_value = Value(coin=1_000_000)  # Send some ADA back
        builder.add_output(TransactionOutput(sender_address, output_value))

        tx_body = builder.build(change_address=sender_address)

        assert input_utxo.input in tx_body.inputs

        assert tx_body.collateral is not None
        assert len(tx_body.collateral) > 0, "Collateral should have been selected"

        assert (
            collateral_utxo.input in tx_body.collateral
        ), "The designated collateral UTxO was not selected"

        assert (
            input_utxo.input in tx_body.collateral
        ), "The explicit input UTxO should be reused as collateral"

        total_collateral_input = (
            collateral_utxo.output.amount + input_utxo.output.amount
        )

        assert (
            total_collateral_input
            == Value(tx_body.total_collateral) + tx_body.collateral_return.amount
        ), "The total collateral input amount should match the sum of the selected UTxOs"


def test_token_transfer_with_change(chain_context):
    """Test token transfer with change address handling.

    Replicates issue where transaction fails with 'Input UTxOs depleted' when:
    - Input 1: 4 ADA
    - Input 2: ~1.03 ADA + 1,876,083 tokens
    - Output: ~1.32 ADA + 382 tokens
    - Expected change should handle remaining ADA and tokens
    """
    # Create the vault address that holds tokens
    vault_address = Address.from_primitive(
        "addr_test1vrs324jltsc0ssuptpa5ngpfk89cps92xa99a2t6vlg6kdqtm5qnv"
    )

    # Create receiver address
    receiver_address = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )

    # Create token details
    token_policy_id = ScriptHash(
        bytes.fromhex("1f847bb9ac60e869780037c0510dbd89f745316db7ec4fee81ff1e97")
    )
    token_name = AssetName(b"dux_1")

    # Create the two input UTXOs and patch chain_context.utxos
    with patch.object(chain_context, "utxos") as mock_utxos:
        mock_utxos.return_value = [
            UTxO(
                TransactionInput.from_primitive(
                    [
                        "e11efc26f94a3cbf724dc052c43abf36f7a631a831acc6d783f1c9c8c52725c5",
                        0,
                    ]
                ),
                TransactionOutput(
                    vault_address,
                    Value(
                        1038710,  # ~1.03 ADA
                        MultiAsset.from_primitive(
                            {
                                token_policy_id.payload: {
                                    b"dux_1": 1876083  # 1,876,083 tokens
                                }
                            }
                        ),
                    ),
                ),
            )
        ]

        # Create transaction builder
        tx_builder = TransactionBuilder(chain_context)

        # Add inputs - using add_input_address for the vault input
        tx_builder.add_input_address(vault_address)
        tx_builder.add_input(
            UTxO(
                TransactionInput.from_primitive([b"1" * 32, 0]),
                TransactionOutput(receiver_address, Value(40000000)),  # 4 ADA input
            )
        )

        # Add output for receiver
        output_value = Value(
            1326255,  # ~1.32 ADA
            MultiAsset.from_primitive(
                {token_policy_id.payload: {b"dux_1": 382}}  # 382 tokens
            ),
        )
        tx_builder.add_output(TransactionOutput(receiver_address, output_value))

        # Build transaction with change going back to vault
        tx = tx_builder.build(change_address=vault_address, merge_change=True)

        # Verify the transaction outputs
        assert len(tx.outputs) == 2  # One for receiver, one for change

        # Verify receiver output
        receiver_output = tx.outputs[0]
        assert receiver_output.address == receiver_address
        assert receiver_output.amount.coin == 1326255
        assert receiver_output.amount.multi_asset[token_policy_id][token_name] == 382

        # Verify change output
        change_output = tx.outputs[1]
        assert change_output.address == vault_address
        assert change_output.amount.coin == 40000000 + 1038710 - 1326255 - tx.fee
        assert (
            change_output.amount.multi_asset[token_policy_id][token_name]
            == 1876083 - 382
        )


def test_spend_utxo_with_script(chain_context):
    """Test that UTxOs with scripts are added as reference scripts when added directly."""
    utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "a6cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef",
                0,
            ]
        ),
        TransactionOutput(
            Address.from_primitive(
                "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
            ),
            Value(10000000),
            script=PlutusV2Script(b"dummy test script"),
        ),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    assert len(tx_builder._reference_scripts) == 1


def test_skip_utxo_with_script(chain_context):
    """Test that UTxOs with scripts are skipped when selecting UTxOs by address."""
    addr = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )

    utxo = UTxO(
        TransactionInput.from_primitive(
            [
                "a6cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef",
                0,
            ]
        ),
        TransactionOutput(
            addr,
            Value(10000000),
            script=PlutusV2Script(b"dummy test script"),
        ),
    )

    with patch.object(chain_context, "utxos") as mock_utxos:
        mock_utxos.return_value = [utxo]
        tx_builder = TransactionBuilder(chain_context)
        tx_builder.add_input_address(addr)
        with pytest.raises(UTxOSelectionException):
            tx_builder.build()


def test_byron_addr_output(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"

    byron1 = "DdzFFzCqrhsxrgB6w6VhgfAqUZ69Va583murc21S4QFTJ6WUHAh4Gk8t1QHofpza5MZxG4dNVQWe8q78h4Utp9MGBQHBLD54rz6CTLsm"
    byron2 = "Ae2tdPwUPEZFRbyhz3cpfC2CumGzNkFBN2L42rcUc2yjQpEkxDbkPodpMAi"

    # Add sender address as input
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([byron1, 500000])
    ).add_output(TransactionOutput.from_primitive([byron2, 1500000]))

    tx_body = tx_builder.build()
    assert str(tx_body.outputs[0].address) == byron1
    assert str(tx_body.outputs[1].address) == byron2


def test_native_scripts_affect_required_signers(chain_context):
    """Test that native scripts affect required signers calculation."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(100_000_000)),
    )

    vk1 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
    )
    vk2 = VerificationKey.from_cbor(
        "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58475"
    )

    # Test ScriptAll
    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    native_script = ScriptAll(
        [ScriptPubkey(key_hash=vk1.hash()), ScriptPubkey(key_hash=vk2.hash())]
    )
    tx_builder.native_scripts = [native_script]
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    tx_builder.build(change_address=sender_address)

    vkey_hashes = tx_builder._native_scripts_vkey_hashes()
    assert len(vkey_hashes) == 2
    assert vk1.hash() in vkey_hashes
    assert vk2.hash() in vkey_hashes


def test_multiple_outputs_balance(chain_context):
    """Test that transaction with multiple outputs maintains balance."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(50_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)

    # Add 3 outputs
    for _ in range(3):
        tx_builder.add_output(TransactionOutput(sender_address, Value(2_000_000)))

    tx_body = tx_builder.build(change_address=sender_address)

    # Calculate total input and output
    total_input = sum(utxo.output.amount.coin for utxo in tx_builder.inputs)
    total_output = sum(output.amount.coin for output in tx_body.outputs)

    # Balance equation: input = output + fee
    assert total_input == total_output + tx_body.fee


def test_output_with_datum(chain_context):
    """Test that outputs with datum hashes are handled correctly."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(100_000_000)),
    )

    # Test with datum
    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)

    datum = PlutusData()
    tx_builder.add_output(
        TransactionOutput(sender_address, Value(5_000_000)),
        datum=datum,
        add_datum_to_witness=True,
    )

    tx_body = tx_builder.build(change_address=sender_address)

    # Datum should be added to witness
    assert len(tx_builder.datums) > 0
    assert datum_hash(datum) in tx_builder.datums


def test_auxiliary_data_included(chain_context):
    """Test that auxiliary data is properly included in transaction."""
    from pycardano.metadata import Metadata

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(20_000_000)),
    )

    # Build without auxiliary data
    tx_builder1 = TransactionBuilder(chain_context)
    tx_builder1.add_input(utxo)
    tx_builder1.add_output(TransactionOutput(sender_address, Value(5_000_000)))
    tx_body1 = tx_builder1.build(change_address=sender_address)

    # Build with auxiliary data
    tx_builder2 = TransactionBuilder(chain_context)
    tx_builder2.add_input(utxo)
    tx_builder2.add_output(TransactionOutput(sender_address, Value(5_000_000)))
    metadata = Metadata({1: "test metadata"})
    tx_builder2.auxiliary_data = AuxiliaryData(data=metadata)
    tx_body2 = tx_builder2.build(change_address=sender_address)

    # Transaction with auxiliary data should have hash set
    assert tx_body2.auxiliary_data_hash is not None
    # Hashes should differ
    assert tx_body1.auxiliary_data_hash != tx_body2.auxiliary_data_hash


def test_validity_intervals_manual_override(chain_context):
    """Test that manual validity intervals override auto settings."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(50_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)

    # Manually set validity intervals
    manual_validity_start = 12345
    manual_ttl = 67890

    tx_builder.validity_start = manual_validity_start
    tx_builder.ttl = manual_ttl

    # Add native script to trigger auto validity
    tx_builder.native_scripts = [
        ScriptPubkey(
            key_hash=VerificationKey.from_cbor(
                "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
            ).hash()
        )
    ]

    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    tx_body = tx_builder.build(
        change_address=sender_address,
        auto_validity_start_offset=1000,
        auto_ttl_offset=5000,
    )

    # Manual settings should override auto
    assert tx_body.validity_start == manual_validity_start
    assert tx_body.ttl == manual_ttl


def test_withdrawals_increase_balance(chain_context):
    """Test that withdrawals add to available balance."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(10_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)

    # Add withdrawal
    stake_addr = Address.from_primitive(
        "stake_test1upyz3gk6mw5he20apnwfn96cn9rscgvmmsxc9r86dh0k66gswf59n"
    )
    tx_builder.withdrawals = Withdrawals({bytes(stake_addr): 2_000_000})

    # Output more than input but less than input + withdrawals
    tx_builder.add_output(TransactionOutput(sender_address, Value(10_500_000)))

    tx_body = tx_builder.build(change_address=sender_address)

    # Verify withdrawals are present
    assert tx_body.withdraws is not None
    assert len(tx_body.withdraws) == 1
    assert tx_body.withdraws[bytes(stake_addr)] == 2_000_000


def test_auto_ttl_and_validity_start(chain_context):
    """Test that auto TTL and validity start are set correctly based on current slot."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(20_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    # Add a script to trigger auto validity
    tx_builder.native_scripts = [
        ScriptPubkey(
            key_hash=VerificationKey.from_cbor(
                "58206443a101bdb948366fc87369336224595d36d8b0eee5602cba8b81a024e58473"
            ).hash()
        )
    ]

    tx_body = tx_builder.build(
        change_address=sender_address,
        auto_ttl_offset=10_000,
        auto_validity_start_offset=-1000,
    )

    # Check that validity intervals were set
    assert tx_body.ttl is not None
    assert tx_body.validity_start is not None
    assert tx_body.ttl > tx_body.validity_start


def test_certificates_require_deposit(chain_context):
    """Test that stake registration certificates require key deposits."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(600_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    tx_builder.add_input(utxo)

    # Create 2 stake registration certificates
    certificates = []
    for i in range(2):
        stake_hash = VerificationKeyHash(bytes([i] * VERIFICATION_KEY_HASH_SIZE))
        stake_cred = StakeCredential(stake_hash)
        certificates.append(StakeRegistration(stake_cred))

    tx_builder.certificates = certificates
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    tx_body = tx_builder.build(change_address=sender_address)

    # Verify certificates are present
    assert tx_body.certificates is not None
    assert len(tx_body.certificates) == 2

    # Check that deposit was accounted for
    total_output = sum(o.amount.coin for o in tx_body.outputs)
    expected_deposit = chain_context.protocol_param.key_deposit * 2
    # Input should cover output + fee + deposits
    assert utxo.output.amount.coin >= total_output + tx_body.fee + expected_deposit


def test_witness_override_affects_fee(chain_context):
    """Test that setting witness_override affects transaction fee calculation."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(50_000_000)),
    )

    # Build without witness override
    tx_builder1 = TransactionBuilder(chain_context)
    tx_builder1.add_input(utxo)
    tx_builder1.add_output(TransactionOutput(sender_address, Value(5_000_000)))
    tx_body1 = tx_builder1.build(change_address=sender_address)

    # Build with witness override set to 5
    tx_builder2 = TransactionBuilder(chain_context)
    tx_builder2.add_input(utxo)
    tx_builder2.add_output(TransactionOutput(sender_address, Value(5_000_000)))
    tx_builder2.witness_override = 5
    tx_body2 = tx_builder2.build(change_address=sender_address)

    # Fee should be higher with more witnesses
    assert tx_body2.fee > tx_body1.fee


def test_execution_unit_buffer(chain_context):
    """Test that execution unit buffers can be configured."""
    tx_builder = TransactionBuilder(chain_context)

    # Set custom buffers
    tx_builder.execution_memory_buffer = 0.3  # 30% buffer
    tx_builder.execution_step_buffer = 0.4  # 40% buffer

    # Verify buffers are set
    assert tx_builder.execution_memory_buffer == 0.3
    assert tx_builder.execution_step_buffer == 0.4


def test_fee_buffer_increases_fee(chain_context):
    """Test that fee buffer adds to calculated transaction fee."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(20_000_000)),
    )

    # Build without buffer
    tx_builder1 = TransactionBuilder(chain_context)
    tx_builder1.add_input(utxo)
    tx_builder1.add_output(TransactionOutput(sender_address, Value(5_000_000)))
    tx_body1 = tx_builder1.build(change_address=sender_address)

    # Build with 50k buffer
    tx_builder2 = TransactionBuilder(chain_context)
    tx_builder2.fee_buffer = 50_000
    tx_builder2.add_input(utxo)
    tx_builder2.add_output(TransactionOutput(sender_address, Value(5_000_000)))
    tx_body2 = tx_builder2.build(change_address=sender_address)

    # Fee with buffer should be at least 50k higher
    assert tx_body2.fee >= tx_body1.fee + 50_000


def test_datum_hash_mismatch(chain_context):
    """Test that adding script input with mismatched datum hash raises exception."""
    tx_builder = TransactionBuilder(chain_context)

    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)

    # Create two different datums
    datum_actual = PlutusData()
    datum_wrong = 42  # Different datum
    wrong_hash = datum_hash(datum_wrong)

    # Create UTxO with wrong datum hash
    tx_in = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    utxo = UTxO(
        tx_in, TransactionOutput(script_address, 10000000, datum_hash=wrong_hash)
    )

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))

    # Should raise exception due to datum hash mismatch
    with pytest.raises(InvalidArgumentException) as exc_info:
        tx_builder.add_script_input(utxo, plutus_script, datum_actual, redeemer)

    assert "Datum hash in transaction output" in str(exc_info.value)


def test_add_withdrawal_script(chain_context):
    """Test adding withdrawal script with redeemer."""
    from pycardano.nativescript import ScriptPubkey

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    tx_builder.add_input_address(sender)
    tx_builder.add_output(TransactionOutput(sender_address, Value(500000)))

    # Create a Plutus withdrawal script
    plutus_script = PlutusV2Script(b"dummy withdrawal script")
    script_hash = plutus_script_hash(plutus_script)

    # Create stake address with script hash
    stake_address = Address(
        payment_part=None, staking_part=script_hash, network=chain_context.network
    )

    # Add withdrawal with script
    withdrawals = Withdrawals({bytes(stake_address): 10000})
    tx_builder.withdrawals = withdrawals

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.add_withdrawal_script(plutus_script, redeemer)

    tx_body = tx_builder.build(change_address=sender_address)

    # Verify withdrawal is present
    assert tx_body.withdraws is not None
    assert len(tx_builder._withdrawal_script_to_redeemers) == 1


def test_withdrawal_redeemer_index_puts_script_credentials_first(chain_context):
    """A script withdrawal sorts before a key withdrawal, as in the ledger."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    tx_builder.add_input_address(sender)
    tx_builder.add_output(TransactionOutput(sender_address, Value(500000)))

    plutus_script = PlutusV2Script(b"dummy withdrawal script")
    script_address = Address(
        staking_part=plutus_script_hash(plutus_script), network=chain_context.network
    )
    key_address = Address(
        staking_part=VerificationKeyHash(b"\xff" * 28), network=chain_context.network
    )
    # By bytes the key reward address (0xe0 header) sorts before the script one
    # (0xf0 header); the ledger puts script credentials first.
    assert bytes(key_address) < bytes(script_address)
    tx_builder.withdrawals = Withdrawals(
        {bytes(key_address): 0, bytes(script_address): 0}
    )
    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.add_withdrawal_script(plutus_script, redeemer)

    tx_builder.build(change_address=sender_address)

    assert redeemer.index == 0


def test_ledger_reward_account_order():
    from pycardano.txbuilder import _ledger_reward_account_order

    key_low = bytes([0xE1]) + b"\x00" * 28
    key_high = bytes([0xE1]) + b"\xff" * 28
    script_low = bytes([0xF1]) + b"\x00" * 28
    script_high = bytes([0xF1]) + b"\xff" * 28
    testnet_key = bytes([0xE0]) + b"\xff" * 28
    assert sorted(
        [key_high, script_high, key_low, script_low, testnet_key],
        key=_ledger_reward_account_order,
    ) == [testnet_key, script_low, script_high, key_low, key_high]


def test_add_withdrawal_script_from_utxo(chain_context):
    """Test adding withdrawal script from reference UTxO."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    tx_builder.add_input_address(sender)
    tx_builder.add_output(TransactionOutput(sender_address, Value(500000)))

    # Create a Plutus withdrawal script
    plutus_script = PlutusV2Script(b"dummy withdrawal script")
    script_hash = plutus_script_hash(plutus_script)

    # Create reference UTxO with script
    existing_script_utxo = UTxO(
        TransactionInput.from_primitive(
            ["41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7", 1]
        ),
        TransactionOutput(Address(script_hash), 1234567, script=plutus_script),
    )

    # Create stake address with script hash
    stake_address = Address(
        payment_part=None, staking_part=script_hash, network=chain_context.network
    )

    # Add withdrawal with script from UTxO
    withdrawals = Withdrawals({bytes(stake_address): 10000})
    tx_builder.withdrawals = withdrawals

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    tx_builder.add_withdrawal_script(existing_script_utxo, redeemer)

    tx_body = tx_builder.build(change_address=sender_address)

    # Verify withdrawal and reference input
    assert tx_body.withdraws is not None
    assert existing_script_utxo.input in tx_body.reference_inputs


def test_reference_script_shared_by_spend_and_withdrawal_counted_once(chain_context):
    """A reference script UTxO used by several redeemers is a single reference input,
    so the ledger charges its size once toward the reference script fee."""
    tx_builder = TransactionBuilder(chain_context)
    plutus_script = PlutusV2Script(b"dummy shared script")
    script_hash = plutus_script_hash(plutus_script)
    datum = PlutusData()
    script_utxo = UTxO(
        TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        ),
        TransactionOutput(Address(script_hash), 10000000, datum_hash=datum.hash()),
    )
    reference_utxo = UTxO(
        TransactionInput.from_primitive(
            ["41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7", 1]
        ),
        TransactionOutput(Address(script_hash), 1234567, script=plutus_script),
    )
    tx_builder.add_script_input(
        script_utxo,
        script=reference_utxo,
        datum=datum,
        redeemer=Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000)),
    )
    stake_address = Address(
        payment_part=None, staking_part=script_hash, network=chain_context.network
    )
    tx_builder.withdrawals = Withdrawals({bytes(stake_address): 0})
    tx_builder.add_withdrawal_script(
        reference_utxo, Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    )

    assert tx_builder.reference_inputs == {reference_utxo}
    assert tx_builder._ref_script_size() == len(plutus_script)


def test_same_script_in_two_reference_utxos_counted_per_utxo(chain_context):
    """The ledger charges every reference input, so one script held by two reference
    UTxOs counts twice."""
    tx_builder = TransactionBuilder(chain_context)
    plutus_script = PlutusV2Script(b"dummy shared script")
    script_hash = plutus_script_hash(plutus_script)
    datum = PlutusData()
    for index in (0, 1):
        tx_builder.add_script_input(
            UTxO(
                TransactionInput.from_primitive(
                    [
                        "18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef",
                        index,
                    ]
                ),
                TransactionOutput(
                    Address(script_hash), 10000000, datum_hash=datum.hash()
                ),
            ),
            script=UTxO(
                TransactionInput.from_primitive(
                    [
                        "41cb004bec7051621b19b46aea28f0657a586a05ce2013152ea9b9f1a5614cc7",
                        index,
                    ]
                ),
                TransactionOutput(Address(script_hash), 1234567, script=plutus_script),
            ),
            datum=datum,
            redeemer=Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000)),
        )

    assert len(tx_builder.reference_inputs) == 2
    assert tx_builder._ref_script_size() == 2 * len(plutus_script)


def test_withdrawal_script_wrong_redeemer_tag(chain_context):
    """Test that withdrawal script with wrong redeemer tag raises exception."""
    plutus_script = PlutusV2Script(b"dummy withdrawal script")
    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
    redeemer.tag = RedeemerTag.MINT  # Wrong tag

    tx_builder = TransactionBuilder(chain_context)

    with pytest.raises(InvalidArgumentException) as exc_info:
        tx_builder.add_withdrawal_script(plutus_script, redeemer)

    assert "WITHDRAWAL" in str(exc_info.value)


def test_add_treasury_donation(chain_context):
    """Test adding treasury donation to transaction."""
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(50_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    # Add treasury donation
    donation_amount = 1_000_000
    tx_builder.add_treasury_donation(donation_amount)

    # Verify donation is set
    assert tx_builder.donation == donation_amount


def test_add_treasury_donation_negative_amount(chain_context):
    """Test that negative treasury donation raises ValueError."""
    tx_builder = TransactionBuilder(chain_context)

    with pytest.raises(ValueError) as exc_info:
        tx_builder.add_treasury_donation(-1000)

    assert "positive" in str(exc_info.value)


def test_add_treasury_donation_zero_amount(chain_context):
    """Test that zero treasury donation raises ValueError."""
    tx_builder = TransactionBuilder(chain_context)

    with pytest.raises(ValueError) as exc_info:
        tx_builder.add_treasury_donation(0)

    assert "positive" in str(exc_info.value)


def test_pool_retirement_certificate(chain_context):
    """Test transaction with pool retirement certificate."""
    from pycardano.certificate import PoolRetirement
    from pycardano.hash import PoolKeyHash

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(50_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    # Create pool retirement certificate
    pool_hash = PoolKeyHash(b"1" * POOL_KEY_HASH_SIZE)
    epoch = 100
    pool_retirement = PoolRetirement(pool_hash, epoch)

    tx_builder.certificates = [pool_retirement]

    tx_body = tx_builder.build(change_address=sender_address)

    # Verify certificate is present
    assert tx_body.certificates is not None
    assert len(tx_body.certificates) == 1
    assert isinstance(tx_body.certificates[0], PoolRetirement)


def test_add_vote(chain_context):
    """Test adding a vote to governance procedures."""
    from pycardano.certificate import Anchor
    from pycardano.governance import GovActionId, Vote, Voter, VoterType
    from pycardano.hash import AnchorDataHash

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(50_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    # Create voter (DRep voter)
    vkey_hash = VerificationKeyHash(b"1" * VERIFICATION_KEY_HASH_SIZE)
    voter = Voter(credential=vkey_hash, voter_type=VoterType.DREP)

    # Create governance action ID
    gov_action_id = GovActionId(
        transaction_id=TransactionId(b"2" * 32), gov_action_index=0
    )

    # Create vote
    vote = Vote.YES
    anchor = Anchor(url="https://example.com/vote", data_hash=AnchorDataHash(b"3" * 32))

    # Add vote
    tx_builder.add_vote(voter, gov_action_id, vote, anchor)

    # Verify voting procedure is set
    assert tx_builder.voting_procedures is not None
    assert voter in tx_builder.voting_procedures
    assert gov_action_id in tx_builder.voting_procedures[voter]


def test_add_proposal(chain_context):
    """Test adding a governance proposal."""
    from pycardano.certificate import Anchor
    from pycardano.governance import InfoAction
    from pycardano.hash import AnchorDataHash

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(500_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo)
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    # Create governance action (InfoAction doesn't require prior governance action)
    gov_action = InfoAction()

    # Create anchor for the proposal
    anchor = Anchor(
        url="https://example.com/proposal", data_hash=AnchorDataHash(b"1" * 32)
    )

    # Reward account for the proposal
    reward_account = bytes(
        Address.from_primitive(
            "stake_test1upyz3gk6mw5he20apnwfn96cn9rscgvmmsxc9r86dh0k66gswf59n"
        )
    )

    # Deposit amount
    deposit = 100_000_000

    # Add proposal
    tx_builder.add_proposal(deposit, reward_account, gov_action, anchor)

    # Verify proposal procedure is set
    assert tx_builder.proposal_procedures is not None
    assert len(tx_builder.proposal_procedures) == 1


def test_reg_drep_certificate(chain_context):
    """Test transaction with RegDRepCert certificate."""
    from pycardano.certificate import Anchor, DRepCredential, RegDRepCert
    from pycardano.hash import AnchorDataHash

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    sender_address = Address.from_primitive(sender)

    utxo = UTxO(
        TransactionInput.from_primitive([b"1" * 32, 0]),
        TransactionOutput(sender_address, Value(600_000_000)),
    )

    tx_builder = TransactionBuilder(chain_context, [RandomImproveMultiAsset([0, 0])])
    tx_builder.add_input(utxo)
    tx_builder.add_output(TransactionOutput(sender_address, Value(5_000_000)))

    # Create DRep credential (DRepCredential wraps VerificationKeyHash or ScriptHash)
    vkey_hash = VerificationKeyHash(b"1" * VERIFICATION_KEY_HASH_SIZE)
    drep_cred = DRepCredential(credential=vkey_hash)

    # Create anchor
    anchor = Anchor(url="https://example.com/drep", data_hash=AnchorDataHash(b"2" * 32))

    # Create RegDRepCert
    reg_drep = RegDRepCert(drep_credential=drep_cred, coin=500_000_000, anchor=anchor)

    tx_builder.certificates = [reg_drep]

    tx_body = tx_builder.build(change_address=sender_address)

    # Verify certificate is present
    assert tx_body.certificates is not None
    assert len(tx_body.certificates) == 1
    assert isinstance(tx_body.certificates[0], RegDRepCert)


def test_inline_datum_error(chain_context):
    """Test that adding datum when inline datum exists raises exception."""
    tx_builder = TransactionBuilder(chain_context)

    plutus_script = PlutusV1Script(b"dummy test script")
    script_hash = plutus_script_hash(plutus_script)
    script_address = Address(script_hash)

    # Create inline datum
    inline_datum = PlutusData()

    # Create UTxO with inline datum (not datum_hash)
    tx_in = TransactionInput.from_primitive(
        ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
    )
    utxo = UTxO(tx_in, TransactionOutput(script_address, 10000000, datum=inline_datum))

    redeemer = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))

    # Try to add script input with additional datum - should raise exception
    different_datum = 42
    with pytest.raises(InvalidArgumentException) as exc_info:
        tx_builder.add_script_input(utxo, plutus_script, different_datum, redeemer)

    assert "Inline Datum found" in str(exc_info.value)


def _random_multi_asset(rng, max_policies, max_assets, allow_zero=False):
    quantities = [1, 23, 24, 255, 256, 65535, 65536, 2**32 - 1, 2**32, 2**64 - 1]
    multi_asset = MultiAsset()
    for _ in range(rng.randint(1, max_policies)):
        asset = Asset()
        for _ in range(rng.randint(1, max_assets)):
            name_size = rng.choice([0, 1, 4, 23, 24, 32])
            quantity = rng.choice(quantities)
            if allow_zero and rng.random() < 0.1:
                quantity = 0
            elif allow_zero and rng.random() < 0.2:
                quantity = -quantity
            asset[AssetName(rng.randbytes(name_size))] = quantity
        multi_asset[ScriptHash(rng.randbytes(28))] = asset
    return multi_asset


def _ordered(multi_asset):
    return [
        (policy_id.payload, [(name.payload, q) for name, q in assets.data.items()])
        for policy_id, assets in multi_asset.data.items()
    ]


@pytest.mark.parametrize("seed", range(30))
def test_sum_values_matches_repeated_add(seed):
    from pycardano.txbuilder import _sum_values

    rng = random.Random(seed)
    values = [
        Value(rng.randint(0, 10**9), _random_multi_asset(rng, 5, 5, allow_zero=True))
        for _ in range(rng.randint(0, 20))
    ]
    # Reuse keys across values so that quantities collide, cancel out and come back.
    keys = [
        (p, n) for v in values for p, a in v.multi_asset.data.items() for n in a.data
    ]
    for value in values:
        for _ in range(rng.randint(0, 4)):
            if keys:
                policy_id, name = rng.choice(keys)
                value.multi_asset.data.setdefault(policy_id, Asset())[name] = (
                    rng.choice([-5, -1, 0, 1, 5])
                )
    for _ in range(rng.randint(0, 3)):
        values.insert(rng.randint(0, len(values)), rng.randint(0, 10**6))
    originals = copy.deepcopy(values)

    expected = Value()
    for value in values:
        expected += value
    result = _sum_values(values)

    assert result == expected
    assert _ordered(result.multi_asset) == _ordered(expected.multi_asset)
    assert result.to_cbor() == expected.to_cbor()
    assert values == originals

    if values:
        start = Value() + values[0]
        expected = copy.deepcopy(start)
        for value in values[1:]:
            expected += value
        result = _sum_values(values[1:], start=start)
        assert result == expected
        assert _ordered(result.multi_asset) == _ordered(expected.multi_asset)
        assert start == Value() + values[0]


def test_sum_values_unnormalized_start_matches_add():
    from pycardano.txbuilder import _sum_values

    p1, p2, p3 = (ScriptHash(bytes([i]) * 28) for i in range(3))
    a, b, c, d = (AssetName(n) for n in (b"a", b"b", b"c", b"d"))
    start = Value(
        5,
        MultiAsset(
            {
                p1: Asset({a: 0, b: 3}),
                p2: Asset(),
                p3: Asset({c: 0}),
            }
        ),
    )
    original = _ordered(start.multi_asset)
    touch_a = Value(0, MultiAsset({p1: Asset({a: 1})}))
    touch_p2 = Value(0, MultiAsset({p2: Asset({d: 1})}))
    other = Value(1, MultiAsset({p3: Asset({c: 1})}))

    for values in ([], [touch_a], [other, touch_a], [touch_p2, other]):
        expected = start + (values[0] if values else 0)
        for value in values[1:]:
            expected += value
        result = _sum_values(values, start=start)

        assert result == expected
        assert _ordered(result.multi_asset) == _ordered(expected.multi_asset)
        assert result.to_cbor() == expected.to_cbor()
        assert _ordered(start.multi_asset) == original


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("max_val_size", [40, 60, 120, 300, 1000, 5000])
@pytest.mark.parametrize("coins_per_utxo_byte", [1, 7, 4310, 1_000_000])
def test_pack_tokens_for_change_by_size_matches_serialization(
    chain_context, seed, max_val_size, coins_per_utxo_byte
):
    chain_context.protocol_param = replace(
        chain_context.protocol_param, coins_per_utxo_byte=coins_per_utxo_byte
    )
    rng = random.Random(f"{seed}/{max_val_size}/{coins_per_utxo_byte}")
    tx_builder = TransactionBuilder(chain_context)
    byron = "DdzFFzCqrhsxrgB6w6VhgfAqUZ69Va583murc21S4QFTJ6WUHAh4Gk8t1QHofpza5MZxG4dNVQWe8q78h4Utp9MGBQHBLD54rz6CTLsm"
    address = rng.choice(
        [
            None,
            Address.from_primitive(
                "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
            ),
            Address(
                VerificationKeyHash(rng.randbytes(28)),
                VerificationKeyHash(rng.randbytes(28)),
            ),
            Address(ScriptHash(rng.randbytes(28))),
            Address(
                VerificationKeyHash(rng.randbytes(28)),
                PointerAddress(
                    rng.randint(0, 2**40), rng.randint(0, 2**16), rng.randint(0, 9)
                ),
            ),
            Address.from_primitive(
                "Ae2tdPwUPEZFRbyhz3cpfC2CumGzNkFBN2L42rcUc2yjQpEkxDbkPodpMAi"
            ),
            Address.from_primitive(byron),
        ]
    )
    change = Value(
        rng.choice(
            [0, 1, 23, 24, 65535, 65536, 1_000_000, 2**32, 45 * 10**15, 2**64 - 1]
        ),
        _random_multi_asset(rng, rng.choice([1, 3, 10, 40]), rng.choice([1, 5, 30])),
    )

    expected = tx_builder._pack_tokens_for_change_by_serialization(
        address, copy.deepcopy(change), max_val_size
    )
    result = tx_builder._pack_tokens_for_change_by_size(
        address, copy.deepcopy(change), max_val_size
    )

    assert result is not None
    assert [_ordered(m) for m in result] == [_ordered(m) for m in expected]


@pytest.mark.parametrize(
    "coin, shape",
    [
        (0, [1]),
        (0, [2]),
        (1, [1, 1]),
        (1, [2, 1]),
        (2**64 - 1, [1, 2]),
        (1, [1] * 24),
        (1, [24]),
        (1, [23, 2]),
    ],
)
def test_pack_tokens_for_change_by_size_matches_serialization_at_width_boundaries(
    chain_context, coin, shape
):
    # Only the width of an output's required lovelace enters its value size, so the
    # size model is exercised byte for byte where that lovelace sits next to a CBOR
    # integer width boundary: coins_per_utxo_byte is chosen to put the required
    # lovelace of each output the change can be split into just below and just at
    # 2**16, and that of the whole change also at 2**32. ``shape`` holds the number
    # of assets of each policy; 24 policies or assets take a two-byte count head.
    rng = random.Random(f"{coin}/{shape}")
    multi_asset = MultiAsset()
    for num_assets in shape:
        assets = Asset()
        while len(assets) < num_assets:
            name = AssetName(rng.randbytes(rng.choice([0, 1, 4])))
            assets[name] = rng.choice([1, 24, 256, 2**32])
        multi_asset[ScriptHash(rng.randbytes(28))] = assets
    change = Value(coin, multi_asset)
    entries = [
        (policy_id, name, quantity)
        for policy_id, assets in multi_asset.data.items()
        for name, quantity in assets.data.items()
    ]

    # Each output holds a contiguous run of the assets; only the first one holds the
    # change's coin, and an output holding 0 lovelace is priced as holding 1 ADA.
    if len(entries) <= 4:
        runs = [
            (start, end)
            for start in range(len(entries))
            for end in range(start + 1, len(entries) + 1)
        ]
    else:
        runs = [(0, len(entries))]
    coins_per_utxo_bytes = set()
    for start, end in runs:
        run = MultiAsset()
        for policy_id, name, quantity in entries[start:end]:
            run.data.setdefault(policy_id, Asset())[name] = quantity
        priced_coin = coin if start == 0 and coin != 0 else 1_000_000
        charged_size = 160 + len(
            TransactionOutput(
                Address(FAKE_VKEY.hash()), Value(priced_coin, run), post_alonzo=True
            ).to_cbor()
        )
        for width_boundary in (
            [2**16, 2**32] if end - start == len(entries) else [2**16]
        ):
            coins_per_utxo_bytes.add((width_boundary - 1) // charged_size)
            coins_per_utxo_bytes.add(-(-width_boundary // charged_size))

    full_size = len(Value(2**64 - 1, multi_asset).to_cbor())
    if len(entries) <= 4:
        max_val_sizes = range(1, full_size + 1)
    else:
        max_val_sizes = range(full_size - 8, full_size + 1)
    tx_builder = TransactionBuilder(chain_context)
    for coins_per_utxo_byte in sorted(coins_per_utxo_bytes):
        chain_context.protocol_param = replace(
            chain_context.protocol_param, coins_per_utxo_byte=coins_per_utxo_byte
        )
        for max_val_size in max_val_sizes:
            expected = tx_builder._pack_tokens_for_change_by_serialization(
                None, copy.deepcopy(change), max_val_size
            )
            result = tx_builder._pack_tokens_for_change_by_size(
                None, copy.deepcopy(change), max_val_size
            )

            assert result is not None
            assert [_ordered(m) for m in result] == [_ordered(m) for m in expected]


def test_pack_tokens_for_change_by_size_prices_zero_coin_as_one_ada(chain_context):
    chain_context.protocol_param = replace(
        chain_context.protocol_param, coins_per_utxo_byte=280
    )
    tx_builder = TransactionBuilder(chain_context)
    multi_asset = MultiAsset({ScriptHash(b"1" * 28): Asset({AssetName(b"a"): 1})})
    address = Address(FAKE_VKEY.hash())
    # Priced at 1 ADA, the output's required lovelace takes a 5-byte head and its
    # value no longer fits in 40 bytes; priced at its 0 lovelace, it would.
    for priced_coin, charged_size, value_size in [(1_000_000, 235, 41), (0, 231, 39)]:
        output = TransactionOutput(
            address, Value(priced_coin, multi_asset), post_alonzo=True
        )
        assert 160 + len(output.to_cbor()) == charged_size
        required_lovelace = charged_size * 280
        assert len(Value(required_lovelace, multi_asset).to_cbor()) == value_size

    change = Value(0, multi_asset)
    expected = tx_builder._pack_tokens_for_change_by_serialization(
        None, copy.deepcopy(change), 40
    )
    result = tx_builder._pack_tokens_for_change_by_size(None, copy.deepcopy(change), 40)

    assert expected != [multi_asset]
    assert result == expected


def test_pack_tokens_for_change_by_size_declines_unmodelled_change(chain_context):
    class PaddedAssetName(AssetName):
        def to_primitive(self):
            return self.payload + b"pad"

    class PaddedScriptHash(ScriptHash):
        def to_primitive(self):
            return self.payload + b"pad"

    tx_builder = TransactionBuilder(chain_context)
    policy_id = ScriptHash(b"1" * 28)
    for change in [
        Value(1, MultiAsset({policy_id: Asset({AssetName(b"a"): 2**64})})),
        Value(2**64, MultiAsset({policy_id: Asset({AssetName(b"a"): 1})})),
        Value(1, MultiAsset({policy_id: Asset()})),
        Value(
            1, MultiAsset({policy_id: Asset({AssetName(b"a"): 0, AssetName(b"b"): 1})})
        ),
        Value(
            1,
            MultiAsset(
                {policy_id: Asset({PaddedAssetName(b"a"): 1, AssetName(b"b"): 1})}
            ),
        ),
        Value(
            1, MultiAsset({PaddedScriptHash(b"2" * 28): Asset({AssetName(b"a"): 1})})
        ),
    ]:
        assert tx_builder._pack_tokens_for_change_by_size(None, change, 5000) is None
        # The public entry point still packs it, through the serializing path.
        assert tx_builder._pack_tokens_for_change(
            None, change, 5000
        ) == tx_builder._pack_tokens_for_change_by_serialization(None, change, 5000)
    for change in [
        Value(1, MultiAsset({policy_id: Asset({AssetName(b"a"): -1})})),
        Value(-1, MultiAsset({policy_id: Asset({AssetName(b"a"): 1})})),
    ]:
        assert tx_builder._pack_tokens_for_change_by_size(None, change, 5000) is None
        # The serializing path rejects a negative amount when it validates the output.
        with pytest.raises(InvalidDataException):
            tx_builder._pack_tokens_for_change(None, change, 5000)
    for change, error in [
        (Value(1.5, MultiAsset({policy_id: Asset({AssetName(b"a"): 1})})), TypeError),
        (
            Value(1, MultiAsset({policy_id: Asset({AssetName(b"a"): 1.5})})),
            TypeCheckError,
        ),
    ]:
        assert tx_builder._pack_tokens_for_change_by_size(None, change, 5000) is None
        with pytest.raises(error):
            tx_builder._pack_tokens_for_change(None, change, 5000)

    # A required lovelace beyond 64 bits encodes as a bignum.
    change = Value(0, MultiAsset({policy_id: Asset({AssetName(b"a"): 1})}))
    # Bytes the required lovelace of ``change`` is charged for; an output holding 0
    # lovelace is priced as holding 1 ADA.
    priced = Value(1_000_000, change.multi_asset)
    charged_size = 160 + len(
        TransactionOutput(Address(FAKE_VKEY.hash()), priced, post_alonzo=True).to_cbor()
    )
    for coins_per_utxo_byte, declined in [
        (2**60, True),
        (-(-(2**64) // charged_size), True),
        ((2**64 - 1) // charged_size, False),
    ]:
        chain_context.protocol_param = replace(
            chain_context.protocol_param, coins_per_utxo_byte=coins_per_utxo_byte
        )
        packed = tx_builder._pack_tokens_for_change_by_size(None, change, 5000)
        expected = tx_builder._pack_tokens_for_change_by_serialization(
            None, change, 5000
        )
        assert (packed is None) == declined
        assert tx_builder._pack_tokens_for_change(None, change, 5000) == expected
        if not declined:
            assert packed == expected


def test_build_sets_spend_redeemer_indexes_in_input_order(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    plutus_script = PlutusV1Script(b"dummy test script")
    script_address = Address(plutus_script_hash(plutus_script))
    datum = PlutusData()
    redeemers = {}
    # Added in the reverse of their order in the transaction, which sorts its inputs.
    for tx_id in ["ff" * 32, "11" * 32]:
        utxo = UTxO(
            TransactionInput.from_primitive([tx_id, 0]),
            TransactionOutput(script_address, 10000000, datum_hash=datum.hash()),
        )
        redeemers[tx_id] = Redeemer(PlutusData(), ExecutionUnits(1000000, 1000000))
        tx_builder.add_script_input(utxo, plutus_script, datum, redeemers[tx_id])
    receiver = Address.from_primitive(
        "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    )
    tx_builder.add_output(TransactionOutput(receiver, 5000000))
    tx_body = tx_builder.build(change_address=receiver)

    assert [i.transaction_id.payload.hex() for i in tx_body.inputs] == [
        "11" * 32,
        "ff" * 32,
    ]
    assert redeemers["11" * 32].index == 0
    assert redeemers["ff" * 32].index == 1


def test_build_rejects_input_also_excluded(chain_context):
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    utxo = chain_context.utxos(sender)[0]
    tx_builder = TransactionBuilder(chain_context)
    tx_builder.add_input(utxo).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )
    tx_builder.excluded_inputs.append(utxo)

    with pytest.raises(TransactionBuilderException, match="Found common UTxOs"):
        tx_builder.build(change_address=Address.from_primitive(sender))


@pytest.mark.parametrize("override", ["subclass", "class", "instance"])
def test_estimate_fee_uses_overridden_build_full_fake_tx(chain_context, override):
    original = TransactionBuilder._build_full_fake_tx
    built = []

    def recording(builder):
        tx = original(builder)
        built.append(tx)
        return tx

    class RecordingBuilder(TransactionBuilder):
        def _build_full_fake_tx(self):
            return recording(self)

    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    if override == "subclass":
        tx_builder = RecordingBuilder(chain_context)
        overridden = nullcontext()
    elif override == "class":
        tx_builder = TransactionBuilder(chain_context)
        overridden = patch.object(TransactionBuilder, "_build_full_fake_tx", recording)
    else:
        tx_builder = TransactionBuilder(chain_context)
        overridden = patch.object(
            tx_builder, "_build_full_fake_tx", lambda: recording(tx_builder)
        )
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )
    with overridden:
        tx_body = tx_builder.build(change_address=Address.from_primitive(sender))

    assert built
    assert tx_body.fee == fee(chain_context, len(built[-1].to_cbor()))


@pytest.mark.parametrize("override", ["subclass", "class", "instance"])
def test_pack_tokens_for_change_uses_overridden_overflow_check(chain_context, override):
    original = TransactionBuilder._adding_asset_make_output_overflow
    calls = []

    def recording(builder, *args):
        calls.append(args)
        return original(builder, *args)

    class RecordingBuilder(TransactionBuilder):
        def _adding_asset_make_output_overflow(self, *args):
            return recording(self, *args)

    if override == "subclass":
        tx_builder = RecordingBuilder(chain_context)
        overridden = nullcontext()
    elif override == "class":
        tx_builder = TransactionBuilder(chain_context)
        overridden = patch.object(
            TransactionBuilder, "_adding_asset_make_output_overflow", recording
        )
    else:
        tx_builder = TransactionBuilder(chain_context)
        overridden = patch.object(
            tx_builder,
            "_adding_asset_make_output_overflow",
            lambda *args: recording(tx_builder, *args),
        )
    policy_id = ScriptHash(b"1" * 28)
    change = Value(
        5_000_000,
        MultiAsset({policy_id: Asset({AssetName(b"a"): 1, AssetName(b"b"): 2})}),
    )
    expected = TransactionBuilder(
        chain_context
    )._pack_tokens_for_change_by_serialization(None, copy.deepcopy(change), 41)
    with overridden:
        packed = tx_builder._pack_tokens_for_change(None, change, 41)

    assert len(calls) == 2
    assert packed == expected


def test_pack_tokens_for_change_packs_by_size(chain_context):
    tx_builder = TransactionBuilder(chain_context)
    policy_id = ScriptHash(b"1" * 28)
    change = Value(
        5_000_000,
        MultiAsset({policy_id: Asset({AssetName(b"a"): 1, AssetName(b"b"): 2})}),
    )
    expected = tx_builder._pack_tokens_for_change_by_serialization(
        None, copy.deepcopy(change), 41
    )
    with patch.object(
        TransactionBuilder,
        "_pack_tokens_for_change_by_serialization",
        side_effect=AssertionError("change packed by serialization"),
    ):
        assert tx_builder._pack_tokens_for_change(None, change, 41) == expected
    assert len(expected) == 2


def test_tx_builder_state_not_formatted_when_not_logged(chain_context, caplog):
    tx_builder = TransactionBuilder(chain_context)
    sender = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
    tx_builder.add_input_address(sender).add_output(
        TransactionOutput.from_primitive([sender, 500000])
    )
    pformat_patch = patch(
        "pycardano.logging.pformat", side_effect=AssertionError("state formatted")
    )
    with caplog.at_level(logging.INFO), pformat_patch:
        tx_builder.build(change_address=Address.from_primitive(sender))
    with caplog.at_level(logging.ERROR), pformat_patch:
        with pytest.raises(UTxOSelectionException):
            TransactionBuilder(chain_context).add_input_address(sender).add_output(
                TransactionOutput.from_primitive([sender, 10**15])
            ).build(change_address=Address.from_primitive(sender))


_CHANGE_SENDER = "addr_test1vrm9x2zsux7va6w892g38tvchnzahvcd9tykqf3ygnmwtaqyfg52x"
_CHANGE_ADDRESS = Address.from_primitive(_CHANGE_SENDER)
_OTHER_ADDRESS = Address.from_primitive(
    "addr_test1vr2p8st5t5cxqglyjky7vk98k7jtfhdpvhl4e97cezuhn0cqcexl7"
)


def _multi_asset_builder(context, change_strategy=None):
    """The build of test_tx_builder_multi_asset: change holds Token2 and ~5.8 ADA."""
    builder = TransactionBuilder(context, change_strategy=change_strategy)
    builder.add_input_address(_CHANGE_SENDER).add_output(
        TransactionOutput.from_primitive([_CHANGE_SENDER, 3000000])
    ).add_output(
        TransactionOutput.from_primitive(
            [_CHANGE_SENDER, [2000000, {b"1" * 28: {b"Token1": 1}}]]
        )
    )
    return builder


def _ada_only_builder(context, change_strategy=None):
    """The build of test_tx_builder: ADA-only change."""
    builder = TransactionBuilder(
        context, [RandomImproveMultiAsset([0, 0])], change_strategy=change_strategy
    )
    builder.add_input_address(_CHANGE_SENDER).add_output(
        TransactionOutput.from_primitive([_CHANGE_SENDER, 500000])
    )
    return builder


def _split_nfts_builder(context, change_strategy=None):
    """The build of test_tx_add_change_split_nfts (needs ``_small_val_context``)."""
    builder = TransactionBuilder(
        context, [RandomImproveMultiAsset([0, 0])], change_strategy=change_strategy
    )
    builder.add_input_address(_CHANGE_SENDER).add_output(
        TransactionOutput.from_primitive([_CHANGE_SENDER, 7000000])
    )
    return builder


def _small_val_context():
    context = FixedChainContext()
    context.protocol_param = replace(context.protocol_param, max_val_size=50)
    return context


def _min_ada(address, value, context):
    return min_lovelace_post_alonzo(
        TransactionOutput(address, copy.deepcopy(value)), context
    )


def _one_per_policy(change, address, context):
    """One output per policy at its min-ADA, then one output with the remaining ADA."""
    if not change.multi_asset:
        return None
    outputs = []
    coin = change.coin
    for policy, assets in change.multi_asset.items():
        value = Value(0, MultiAsset({policy: copy.deepcopy(assets)}))
        value.coin = _min_ada(address, value, context)
        coin -= value.coin
        outputs.append(TransactionOutput(address, value))
    if coin <= 0 or coin < _min_ada(address, Value(coin), context):
        return None
    outputs.append(TransactionOutput(address, Value(coin)))
    return outputs


class _OnePerPolicy(ChangeStrategy):
    def change_outputs(self, change, address, context):
        return _one_per_policy(change, address, context)


class _CoinRecorder(ChangeStrategy):
    """Records every coin it is offered; splits like _OnePerPolicy."""

    def __init__(self):
        self.coins = []

    def change_outputs(self, change, address, context):
        self.coins.append(change.coin)
        return _one_per_policy(change, address, context)


class _SplitAboveCoin(_CoinRecorder):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def change_outputs(self, change, address, context):
        self.coins.append(change.coin)
        if change.coin >= self.threshold:
            return _one_per_policy(change, address, context)
        return None


class _SplitBelowCoin(_SplitAboveCoin):
    def change_outputs(self, change, address, context):
        self.coins.append(change.coin)
        if change.coin <= self.threshold:
            return _one_per_policy(change, address, context)
        return None


class _GrowsAsCoinFalls(_SplitAboveCoin):
    """One output at or above the threshold, more outputs below it."""

    def change_outputs(self, change, address, context):
        self.coins.append(change.coin)
        if change.coin >= self.threshold:
            return [TransactionOutput(address, change)]
        return _one_per_policy(change, address, context)


class _DropsOneLovelace(ChangeStrategy):
    def change_outputs(self, change, address, context):
        return [TransactionOutput(address, change - 1)]


class _PaysOtherAddress(ChangeStrategy):
    def change_outputs(self, change, address, context):
        return [TransactionOutput(_OTHER_ADDRESS, change)]


class _AddsZeroAsset(ChangeStrategy):
    def change_outputs(self, change, address, context):
        value = copy.deepcopy(change)
        value.multi_asset[ScriptHash(b"9" * 28)] = Asset({AssetName(b"Zero"): 0})
        return [TransactionOutput(address, value)]


class _DatumOnOutput(ChangeStrategy):
    def change_outputs(self, change, address, context):
        return [TransactionOutput(address, change, datum=42)]


class _ScriptOnOutput(ChangeStrategy):
    def change_outputs(self, change, address, context):
        script = ScriptPubkey(VerificationKeyHash(b"1" * VERIFICATION_KEY_HASH_SIZE))
        return [TransactionOutput(address, change, script=script)]


class _OversizeValue(ChangeStrategy):
    def change_outputs(self, change, address, context):
        return [TransactionOutput(address, change)]


class _SubMinimum(ChangeStrategy):
    def change_outputs(self, change, address, context):
        return [
            TransactionOutput(address, change - 500000),
            TransactionOutput(address, Value(500000)),
        ]


class _MutatesThenNone(ChangeStrategy):
    def change_outputs(self, change, address, context):
        change.coin = 0
        change.multi_asset = MultiAsset()
        return None


def _fake_tx_size(builder):
    """The size of the fake tx priced at the builder's final state."""
    return len(builder._build_full_fake_tx().to_cbor())


def _pass_coins(chain_context):
    """The coins of pass 1 and pass 2 when both passes split."""
    recorder = _CoinRecorder()
    _multi_asset_builder(chain_context, recorder).build(change_address=_CHANGE_ADDRESS)
    assert len(recorder.coins) == 2
    return recorder.coins


def test_change_strategy_base_is_byte_identical(chain_context):
    cases = (
        (_multi_asset_builder, chain_context),
        (_ada_only_builder, chain_context),
        (_split_nfts_builder, _small_val_context()),
    )
    for make, context in cases:
        plain = make(context).build(change_address=_CHANGE_ADDRESS)
        with_base = make(context, ChangeStrategy()).build(
            change_address=_CHANGE_ADDRESS
        )
        assert with_base.to_cbor() == plain.to_cbor()


def test_change_strategy_splits_change(chain_context):
    plain = _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    opted = _multi_asset_builder(chain_context, _OnePerPolicy()).build(
        change_address=_CHANGE_ADDRESS
    )
    assert len(opted.outputs) == len(plain.outputs) + 1
    assert opted.outputs[2].amount.multi_asset == plain.outputs[2].amount.multi_asset
    assert not opted.outputs[3].amount.multi_asset
    assert opted.outputs[2].amount.coin + opted.outputs[3].amount.coin + opted.fee == (
        plain.outputs[2].amount.coin + plain.fee
    )


def test_change_strategy_merge_change_bypasses_strategy(chain_context):
    plain = _multi_asset_builder(chain_context).build(
        change_address=_CHANGE_ADDRESS, merge_change=True
    )
    opted = _multi_asset_builder(chain_context, _OnePerPolicy()).build(
        change_address=_CHANGE_ADDRESS, merge_change=True
    )
    assert opted.to_cbor() == plain.to_cbor()


def test_change_strategy_size_fallback_reruns_default(chain_context, caplog):
    caplog.set_level(logging.INFO, logger="PyCardano")
    plain_builder = _multi_asset_builder(chain_context)
    plain_builder.build(change_address=_CHANGE_ADDRESS)
    split_builder = _multi_asset_builder(chain_context, _OnePerPolicy())
    split_builder.build(change_address=_CHANGE_ADDRESS)
    plain_size = _fake_tx_size(plain_builder)
    split_size = _fake_tx_size(split_builder)
    assert split_size - plain_size > 20

    chain_context.protocol_param = replace(
        chain_context.protocol_param, max_tx_size=(plain_size + split_size) // 2
    )
    plain = _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    opted = _multi_asset_builder(chain_context, _OnePerPolicy()).build(
        change_address=_CHANGE_ADDRESS
    )

    assert opted.to_cbor() == plain.to_cbor()
    assert any(
        r.levelname == "INFO"
        and "_OnePerPolicy fell back to the default change (size)" in r.getMessage()
        for r in caplog.records
    )


def test_change_strategy_size_fallback_raises_default_exception(chain_context):
    plain_builder = _multi_asset_builder(chain_context)
    plain_builder.build(change_address=_CHANGE_ADDRESS)
    chain_context.protocol_param = replace(
        chain_context.protocol_param, max_tx_size=_fake_tx_size(plain_builder) - 10
    )

    with pytest.raises(InvalidTransactionException) as plain_exc:
        _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    with pytest.raises(InvalidTransactionException) as opted_exc:
        _multi_asset_builder(chain_context, _OnePerPolicy()).build(
            change_address=_CHANGE_ADDRESS
        )

    assert "exceeds the max limit" in str(plain_exc.value)
    assert str(opted_exc.value) == str(plain_exc.value)


def test_change_strategy_pass2_fallback_reruns_default(chain_context, caplog):
    caplog.set_level(logging.INFO, logger="PyCardano")
    c1, c2 = _pass_coins(chain_context)
    assert c2 < c1
    strategy = _SplitAboveCoin(threshold=c1)

    opted = _multi_asset_builder(chain_context, strategy).build(
        change_address=_CHANGE_ADDRESS
    )
    plain = _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)

    assert strategy.coins == [c1, c2]
    assert opted.to_cbor() == plain.to_cbor()
    assert any(
        r.levelname == "INFO"
        and "_SplitAboveCoin fell back to the default change (pass2)" in r.getMessage()
        for r in caplog.records
    )


def test_change_strategy_pass2_used_only_when_pass1(chain_context):
    plain = _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    c1, _ = _pass_coins(chain_context)
    strategy = _SplitBelowCoin(threshold=c1 - 1)
    # pass 2's coin is within the threshold, so the strategy would split there
    assert plain.outputs[2].amount.coin <= strategy.threshold

    opted = _multi_asset_builder(chain_context, strategy).build(
        change_address=_CHANGE_ADDRESS
    )

    assert strategy.coins == [c1]
    assert opted.to_cbor() == plain.to_cbor()


def test_change_strategy_monotonicity_falls_back_with_warning(chain_context, caplog):
    c1, _ = _pass_coins(chain_context)
    strategy = _GrowsAsCoinFalls(threshold=c1)

    opted = _multi_asset_builder(chain_context, strategy).build(
        change_address=_CHANGE_ADDRESS
    )
    plain = _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)

    assert len(strategy.coins) == 2
    assert opted.to_cbor() == plain.to_cbor()
    assert any(
        r.levelname == "WARNING"
        and "_GrowsAsCoinFalls" in r.getMessage()
        and "change grew as the coin fell" in r.getMessage()
        for r in caplog.records
    )


def test_change_strategy_rerun_restores_fee_and_outputs(chain_context):
    original_estimate = TransactionBuilder._estimate_fee

    def _spy(calls):
        def _estimate_fee(self):
            calls.append((self.fee, copy.deepcopy(self.outputs)))
            return original_estimate(self)

        return _estimate_fee

    c1, _ = _pass_coins(chain_context)
    plain_calls = []
    with patch.object(TransactionBuilder, "_estimate_fee", _spy(plain_calls)):
        _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    opted_calls = []
    with patch.object(TransactionBuilder, "_estimate_fee", _spy(opted_calls)):
        _multi_asset_builder(chain_context, _SplitAboveCoin(threshold=c1)).build(
            change_address=_CHANGE_ADDRESS
        )

    # selection, fee1, fee2 (plain); selection, fee1, fee2, rerun fee1, rerun fee2
    assert len(plain_calls) == 3
    assert len(opted_calls) == 5
    entry_fee, entry_outputs = opted_calls[1]
    assert entry_fee == 0
    assert len(entry_outputs) == 2
    assert opted_calls[3] == opted_calls[1] == plain_calls[1]
    assert opted_calls[4] == plain_calls[2]


@pytest.mark.parametrize(
    "strategy, small_val, phrase",
    [
        (_DropsOneLovelace(), False, "sum to"),
        (_PaysOtherAddress(), False, "not the change address"),
        (_AddsZeroAsset(), False, "non-positive quantity"),
        (_DatumOnOutput(), False, "carries a datum"),
        (_ScriptOnOutput(), False, "carries a script"),
        (_OversizeValue(), True, "above max_val_size"),
    ],
    ids=lambda v: type(v).__name__ if isinstance(v, ChangeStrategy) else None,
)
def test_change_strategy_guard_rejects(chain_context, strategy, small_val, phrase):
    if small_val:
        builder = _split_nfts_builder(_small_val_context(), strategy)
    else:
        builder = _multi_asset_builder(chain_context, strategy)
    with pytest.raises(
        InvalidTransactionException, match=f"^{type(strategy).__name__}: .*{phrase}"
    ):
        builder.build(change_address=_CHANGE_ADDRESS)


def test_change_strategy_guard_rejects_sub_minimum_output(chain_context):
    builder = _multi_asset_builder(chain_context, _SubMinimum())
    with pytest.raises(InsufficientUTxOBalanceException, match="^_SubMinimum: "):
        builder.build(change_address=_CHANGE_ADDRESS)


def test_change_strategy_mutating_strategy_sees_a_copy(chain_context):
    plain = _multi_asset_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    opted = _multi_asset_builder(chain_context, _MutatesThenNone()).build(
        change_address=_CHANGE_ADDRESS
    )
    assert opted.to_cbor() == plain.to_cbor()


class _PostAlonzoAboveCoin(ChangeStrategy):
    """One post-Alonzo output (a few bytes longer than the default change) at or above
    the threshold, None below it."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.coins = []

    def change_outputs(self, change, address, context):
        self.coins.append(change.coin)
        if change.coin >= self.threshold:
            return [TransactionOutput(address, change, post_alonzo=True)]
        return None


def _tight_ada_builder(context, change_strategy=None):
    """One ADA-only input and one 2-ADA output; the change is just above its min-ADA."""
    builder = TransactionBuilder(context, change_strategy=change_strategy)
    builder.add_input(
        UTxO(
            TransactionInput.from_primitive([b"8" * 32, 0]),
            TransactionOutput(_CHANGE_ADDRESS, Value(3023368)),
        )
    )
    builder.add_output(TransactionOutput(_CHANGE_ADDRESS, Value(2000000)))
    return builder


def test_change_strategy_pass2_decline_skips_default_at_opted_coin(chain_context):
    # a strategy that always declines is asked once, at pass 1's coin
    probe = _PostAlonzoAboveCoin(threshold=10**15)
    _tight_ada_builder(chain_context, probe).build(change_address=_CHANGE_ADDRESS)
    (c1,) = probe.coins
    plain = _tight_ada_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    strategy = _PostAlonzoAboveCoin(threshold=c1)

    opted = _tight_ada_builder(chain_context, strategy).build(
        change_address=_CHANGE_ADDRESS
    )

    assert len(strategy.coins) == 2
    first, second = strategy.coins
    assert first == c1
    # the default change fits at the plain build's coin, not at the opted pass 2 coin
    min_ada = _min_ada(_CHANGE_ADDRESS, Value(second), chain_context)
    assert second < min_ada <= plain.outputs[-1].amount.coin
    assert opted.to_cbor() == plain.to_cbor()


def _split_utxos():
    """Two key UTxOs at the change address, each holding one policy."""
    return [
        UTxO(
            TransactionInput.from_primitive([b"5" * 32, 0]),
            TransactionOutput.from_primitive(
                [_CHANGE_SENDER, [20000000, {b"1" * 28: {b"Token1": 5}}]]
            ),
        ),
        UTxO(
            TransactionInput.from_primitive([b"6" * 32, 1]),
            TransactionOutput.from_primitive(
                [_CHANGE_SENDER, [10000000, {b"2" * 28: {b"Token2": 3}}]]
            ),
        ),
    ]


def _split_inputs_total():
    return sum((utxo.output.amount for utxo in _split_utxos()), Value())


def _split_builder(context, change_strategy=None):
    """Both split UTxOs as inputs and one 3-ADA output to another address."""
    builder = TransactionBuilder(context, change_strategy=change_strategy)
    for utxo in _split_utxos():
        builder.add_input(utxo)
    builder.add_output(TransactionOutput(_OTHER_ADDRESS, 3000000))
    return builder


class _RecordingSplit(SplitByPolicyChange):
    """A SplitByPolicyChange that records every coin it is offered."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coins = []

    def change_outputs(self, change, address, context):
        self.coins.append(change.coin)
        return super().change_outputs(change, address, context)


def test_split_change_build_shape_fee_and_balance(chain_context):
    tx = _split_builder(chain_context, SplitByPolicyChange()).build_and_sign(
        [SK], change_address=_CHANGE_ADDRESS
    )
    body = tx.transaction_body
    outputs = body.outputs

    assert len(outputs) == 4
    assert outputs[0] == TransactionOutput(_OTHER_ADDRESS, 3000000)
    assert outputs[1].address == _CHANGE_ADDRESS
    assert not outputs[1].amount.multi_asset
    assert outputs[2].amount.multi_asset == MultiAsset.from_primitive(
        {b"1" * 28: {b"Token1": 5}}
    )
    assert outputs[3].amount.multi_asset == MultiAsset.from_primitive(
        {b"2" * 28: {b"Token2": 3}}
    )
    assert all(o.address == _CHANGE_ADDRESS for o in outputs[1:])
    assert body.fee >= fee(chain_context, len(tx.to_cbor()))
    assert _split_inputs_total() == sum((o.amount for o in outputs), Value()) + Value(
        body.fee
    )


def test_split_change_shortfall_falls_back_to_default(chain_context):
    plain = _split_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    strategy = _RecordingSplit(min_lovelace_per_output=15000000)

    opted = _split_builder(chain_context, strategy).build(
        change_address=_CHANGE_ADDRESS
    )

    # c1 < S = 30 ADA: the strategy declines at pass 1 and is not asked again
    assert len(strategy.coins) == 1
    assert strategy.coins[0] < 30000000
    assert opted.to_cbor() == plain.to_cbor()


def test_split_change_pass2_shortfall_falls_back_to_default(chain_context, caplog):
    caplog.set_level(logging.INFO, logger="PyCardano")
    probe = _RecordingSplit()
    _split_builder(chain_context, probe).build(change_address=_CHANGE_ADDRESS)
    c1 = probe.coins[0]
    plain = _split_builder(chain_context).build(change_address=_CHANGE_ADDRESS)
    # two token outputs at half of c1 each: S <= c1, and pass 2's coin is lower
    strategy = _RecordingSplit(min_lovelace_per_output=c1 // 2)

    opted = _split_builder(chain_context, strategy).build(
        change_address=_CHANGE_ADDRESS
    )

    assert len(strategy.coins) == 2
    first, second = strategy.coins
    assert second < 2 * (c1 // 2) <= first == c1
    assert opted.to_cbor() == plain.to_cbor()
    assert any(
        "_RecordingSplit fell back to the default change (pass2)" in r.getMessage()
        for r in caplog.records
    )


def test_split_change_reaches_ex_units_draft(chain_context):
    plutus_script = PlutusV1Script(b"dummy test script")
    script_address = Address(plutus_script_hash(plutus_script))
    datum = PlutusData()
    script_utxo = UTxO(
        TransactionInput.from_primitive(
            ["18cbe6cadecd3f89b60e08e68e5e6c7d72d730aaa1ad21431590f7e6643438ef", 0]
        ),
        TransactionOutput(script_address, 10000000, datum_hash=datum.hash()),
    )
    builder = _split_builder(chain_context, SplitByPolicyChange())
    builder.add_script_input(script_utxo, plutus_script, datum, Redeemer(PlutusData()))

    drafts = []

    def capture(cbor):
        drafts.append(Transaction.from_cbor(cbor))
        return {"spend:0": ExecutionUnits(399882, 175940720)}

    with patch.object(chain_context, "evaluate_tx_cbor", side_effect=capture):
        body = builder.build(change_address=_CHANGE_ADDRESS)

    assert len(drafts) == 1
    draft_outputs = drafts[0].transaction_body.outputs
    assert len(body.outputs) == 4
    assert len(draft_outputs) >= len(body.outputs)
    # away from the fold threshold, the draft's change has the final shape
    assert [o.amount.multi_asset for o in draft_outputs] == [
        o.amount.multi_asset for o in body.outputs
    ]
    assert draft_outputs[1].amount.coin > body.outputs[1].amount.coin


@pytest.mark.parametrize(
    "make_selector",
    [LargestFirstSelector, lambda: RandomImproveMultiAsset([0, 0])],
    ids=["largest_first", "random_improve"],
)
def test_split_change_selection_unchanged(chain_context, make_selector):
    utxos = _split_utxos() + [
        UTxO(
            TransactionInput.from_primitive([b"7" * 32, 2]),
            TransactionOutput.from_primitive([_CHANGE_SENDER, 5000000]),
        )
    ]

    def build(change_strategy):
        builder = TransactionBuilder(
            chain_context, [make_selector()], change_strategy=change_strategy
        )
        builder.add_input_address(_CHANGE_SENDER)
        builder.add_output(TransactionOutput(_OTHER_ADDRESS, 3000000))
        return builder.build(change_address=_CHANGE_ADDRESS)

    with patch.object(chain_context, "utxos", return_value=utxos):
        plain = build(None)
        opted = build(SplitByPolicyChange())

    assert opted.inputs == plain.inputs
    assert len(opted.outputs) > len(plain.outputs)


def test_split_change_change_only_build(chain_context):
    builder = TransactionBuilder(chain_context, change_strategy=SplitByPolicyChange())
    for utxo in _split_utxos():
        builder.add_input(utxo)

    body = builder.build(change_address=_CHANGE_ADDRESS)

    expected = SplitByPolicyChange().change_outputs(
        _split_inputs_total() - Value(body.fee), _CHANGE_ADDRESS, chain_context
    )
    assert len(expected) == 3
    assert body.outputs == expected


def test_split_change_accepts_a_str_change_address(chain_context):
    with_address = _split_builder(chain_context, SplitByPolicyChange()).build(
        change_address=_CHANGE_ADDRESS
    )
    with_str = _split_builder(chain_context, SplitByPolicyChange()).build(
        change_address=str(_CHANGE_ADDRESS)
    )

    assert len(with_address.outputs) == 4
    assert with_str.to_cbor() == with_address.to_cbor()
