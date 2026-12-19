import {endpoint} from '../utils/response.js';
import {cases} from '../services/cases.js';
export default endpoint({GET: async (req, params) => Response.json(await cases(Object.fromEntries(params)))},{frontend:true});
