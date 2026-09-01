/** Preserve a user's manual-action choice until it is sent and confirmed. */
export class ActionSelectionDraft {
  #value = null;

  choose(actionCode) {
    if (typeof actionCode !== 'string' || actionCode.length === 0) {
      throw new TypeError('actionCode must be a non-empty string');
    }
    this.#value = actionCode;
  }

  clear() {
    this.#value = null;
  }

  displayedValue(agentActionCode) {
    return this.#value ?? agentActionCode;
  }
}
