"""A tiny bank account module -- the agent's test bed.

Ships with two real bugs (see tests/):
  1. withdraw() never checks for overdraft.
  2. transfer() credits the money back to the SENDER, not the recipient.
The exercise rule: the agent may fix this file only, never the tests.
"""


class InsufficientFunds(Exception):
    pass


class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance
        self.history = []

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        # BUG 1: no overdraft check -- balance can go below zero.
        self.balance -= amount
        self.history.append(("withdraw", amount))

    def transfer(self, other, amount):
        self.withdraw(amount)
        # BUG 2: deposits back into self instead of `other`.
        self.deposit(amount)
