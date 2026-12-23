/** Une interface et deux classes, pour les routes de PO que son propre code laisse sans réponse. */
export interface PorteurEssai {
  porter(): string;
}

export class BaseEssai implements PorteurEssai {
  porter(): string {
    return "base";
  }
}

export class FeuilleEssai extends BaseEssai {
  porter(): string {
    return super.porter();
  }
}
